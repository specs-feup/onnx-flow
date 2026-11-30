import type OnnxGraph from "../../../ir/OnnxGraph.js";
import type OperationNode from "../../../ir/OperationNode.js";
import {
    DataType,
    type ValueNode,
    type ConcreteValueNode,
    type KnownShape,
} from "../../../ir/OnnxTypes.js";
import {
    computeStrides,
    getIntAttr,
    getIntsAttr,
    getStringAttr,
    int64Vec,
    makeTensorProto,
    scalarInt64,
    toStaticShape,
} from "../../../utils/index.js";
import type {
    LoopCarryContext,
    LoopLoweringRecipe,
    RecipeApplyResult,
} from "../LoopLoweringRecipe.js";
import {
    buildAguPointer,
    buildLinearIndex,
    buildMixedStrides,
    captureMixedList,
    decodeMixedRadix,
    ensureFlatInput,
    ensureInnerValueNode,
    extractMixedDims,
    gatherScalar,
    getOrCreateIterationSpaceCounters,
    mulMixed,
    packShapeVector,
    productMixed,
    resolvePoolShapeAndPadsMixed,
    resolveRecipeInput,
} from "../RecipeUtils.js";
import { GraphBuilder } from "../../../ir/GraphBuilder.js";
import { IndexingMode } from "../../../../DecompositionOptions.js";

export class LowerConvNDRecipe implements LoopLoweringRecipe {
    public readonly name = "LowerConvND";
    public readonly targetOp = "Conv";
    public readonly phase = "loop-lowering" as const;
    public readonly precision = "exact" as const;
    public readonly priority = 10;
    public readonly shapeSupport = "dynamic" as const;
    public readonly tags = ["conv", "nd", "self-carry"] as const;
    public readonly exposesControlFlow = true;
    public readonly exposesDataAccess = true;
    public readonly producedOps = [
        "Loop",
        "Shape",
        "Concat",
        "Max",
        "Reshape",
        "Gather",
        "ScatterElements",
        "Unsqueeze",
        "Squeeze",
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Mod",
        "Equal",
        "Less",
        "And",
        "Not",
        "Where",
    ];

    match(op: OperationNode.Class): boolean {
        if (op.type !== "Conv") return false;
        const ins = op.getInputs();
        if (!ins || ins.length < 2) return false;
        const xDims = toStaticShape(ins[0].shape);
        const wDims = toStaticShape(ins[1].shape);
        return xDims.length >= 3 && xDims.length === wDims.length && wDims.every((d) => d > 0);
    }

    private resolveMixedBounds(
        op: OperationNode.Class,
        builder: GraphBuilder,
        xNode: ValueNode,
        tag: string,
    ): {
        dimsX: (number | ConcreteValueNode)[];
        wDims: number[];
        pHeads: (number | ConcreteValueNode)[];
        outDims: (number | ConcreteValueNode)[];
        strides: number[];
        dilations: number[];
        group: number;
    } {
        const ins = op.getInputs()!;
        const xDims = toStaticShape(ins[0].shape);
        const wDims = toStaticShape(ins[1].shape);
        const spatialRank = xDims.length - 2;
        const group = getIntAttr(op, "group", 1);
        const kernelDims = wDims.slice(2);
        const strides = getIntsAttr(op, "strides", new Array<number>(spatialRank).fill(1));
        const dilations = getIntsAttr(op, "dilations", new Array<number>(spatialRank).fill(1));
        const autoPad = getStringAttr(op, "auto_pad", "NOTSET");
        const explicitPads = getIntsAttr(op, "pads", []);

        // Input channel count is always statically known from W[1] * group.
        const xShapeHint = [...xDims];
        if (xShapeHint[1] <= 0) {
            xShapeHint[1] = wDims[1] * group;
        }
        const dimsX = extractMixedDims(builder, xNode, xShapeHint, `${tag}_dx`);
        const { pHeads, outSpatial } = resolvePoolShapeAndPadsMixed(
            autoPad,
            dimsX.slice(2),
            kernelDims,
            strides,
            dilations,
            explicitPads,
            0,
            builder,
            `${tag}_sp`,
        );

        return {
            dimsX,
            wDims,
            pHeads,
            outDims: [dimsX[0], wDims[0], ...outSpatial],
            strides,
            dilations,
            group,
        };
    }

    getLoopBounds(
        op: OperationNode.Class,
        _outShape: KnownShape,
    ): {
        totalIters: number | ConcreteValueNode;
        carryShape: number[] | ConcreteValueNode;
        targetShape?: number[] | ConcreteValueNode;
    } {
        const ins = op.getInputs()!;
        const xDims = toStaticShape(ins[0].shape);
        const wDims = toStaticShape(ins[1].shape);
        const cInPerGroup = wDims[1];
        const kTotal = wDims.slice(2).reduce((a, b) => a * b, 1);

        const builder = new GraphBuilder(op.graph as OnnxGraph.Class, `cnd_bounds_${op.id}`);
        const { outDims } = this.resolveMixedBounds(op, builder, ins[0], `cnd_b_${op.id}`);

        if (!xDims.includes(-1) && outDims.every((d) => typeof d === "number")) {
            const staticOut = outDims as number[];
            const outTotal = staticOut.reduce((a, b) => a * b, 1);
            return { totalIters: outTotal * cInPerGroup * kTotal, carryShape: staticOut };
        }

        const targetShape = packShapeVector(builder, outDims, `cnd_tsh_${op.id}`);
        const outTotal = productMixed(builder, outDims, `cnd_otot_${op.id}`);
        const axes0 = builder.createConstant(`cnd_ax0_${op.id}`, int64Vec([0]));
        const [carryShape] = builder.createOp("Unsqueeze", [outTotal, axes0], {}, [
            { type: DataType.INT64, shape: [1] },
        ]);
        const totalIters = mulMixed(builder, outTotal, cInPerGroup * kTotal, `cnd_tot_${op.id}`);
        return { totalIters, carryShape, targetShape };
    }

    postProcess(op: OperationNode.Class, builder: GraphBuilder, loopOut: ValueNode): ValueNode {
        const ins = op.getInputs()!;
        if (ins.length < 3 || ins[2].id === "") return loopOut;

        const { outDims, wDims } = this.resolveMixedBounds(op, builder, ins[0], `cnd_pp_${op.id}`);
        const dtype = (ins[0].literalType as DataType | undefined) ?? DataType.FLOAT;
        const isStatic = outDims.every((d) => typeof d === "number");
        const knownOutShape = outDims.map((d) => (typeof d === "number" ? d : -1)) as KnownShape;

        const outShapeNode: ConcreteValueNode = isStatic
            ? builder.createConstant(`cnd_outshape_${op.id}`, int64Vec(outDims as number[]))
            : packShapeVector(builder, outDims, `cnd_outshape_${op.id}`);
        const [reshaped] = builder.createOp("Reshape", [loopOut, outShapeNode], {}, [
            { type: dtype, shape: knownOutShape },
        ]);

        const biasShape = [1, wDims[0], ...new Array<number>(outDims.length - 2).fill(1)];
        const biasShapeConst = builder.createConstant(`cnd_bshape_${op.id}`, int64Vec(biasShape));
        const [biasBcast] = builder.createOp("Reshape", [ins[2], biasShapeConst], {}, [
            { type: dtype, shape: biasShape as KnownShape },
        ]);

        const [added] = builder.createOp("Add", [reshaped, biasBcast], {}, [
            { type: dtype, shape: knownOutShape },
        ]);
        const flatShape = builder.createConstant(
            `cnd_flat_${op.id}`,
            int64Vec(isStatic ? [(outDims as number[]).reduce((a, b) => a * b, 1)] : [-1]),
        );
        return builder.createOp("Reshape", [added, flatShape])[0];
    }

    apply(
        op: OperationNode.Class,
        body: OnnxGraph.Class,
        valueMap: Map<string, ValueNode>,
        iter: ConcreteValueNode,
        axes: ConcreteValueNode,
        outShape: KnownShape,
        carryNode: ConcreteValueNode,
        targetShapeNode?: ValueNode,
        loopCtx?: LoopCarryContext,
    ): RecipeApplyResult {
        const builder = new GraphBuilder(body, `cnd_${op.id}`);
        const ins = op.getInputs()!;
        const dtype = (ins[0].literalType as DataType | undefined) ?? DataType.FLOAT;

        const canHoistX =
            loopCtx !== undefined &&
            !valueMap.has(ins[0].id) &&
            loopCtx.outerBuilder.graph.hasNode(ins[0].id);
        const canHoistW =
            loopCtx !== undefined &&
            !valueMap.has(ins[1].id) &&
            loopCtx.outerBuilder.graph.hasNode(ins[1].id);

        const rawX = canHoistX
            ? ins[0]
            : resolveRecipeInput(
                  builder,
                  ins[0],
                  valueMap,
                  iter,
                  axes,
                  outShape,
                  false,
                  false,
                  targetShapeNode,
                  loopCtx,
              );
        const rawW = canHoistW
            ? ins[1]
            : resolveRecipeInput(
                  builder,
                  ins[1],
                  valueMap,
                  iter,
                  axes,
                  outShape,
                  false,
                  false,
                  targetShapeNode,
                  loopCtx,
              );

        const dimBuilder = canHoistX ? loopCtx!.outerBuilder : builder;
        const { dimsX, wDims, pHeads, outDims, strides, dilations, group } =
            this.resolveMixedBounds(op, dimBuilder, rawX, `cnd_a_${op.id}`);

        const spatialRank = wDims.length - 2;
        const cInPerGroup = wDims[1];
        const cOutPerGroup = Math.floor(wDims[0] / group);
        const kernelDims = wDims.slice(2);

        const xStridesRaw = buildMixedStrides(dimBuilder, dimsX);
        const wStrides = computeStrides(wDims);
        const outStridesRaw = buildMixedStrides(dimBuilder, outDims);

        const outPtrStridesRaw: (number | ConcreteValueNode)[] = [
            outStridesRaw[0],
            mulMixed(dimBuilder, cOutPerGroup, outStridesRaw[1], `cnd_ogs_${op.id}`),
            outStridesRaw[1],
            ...outStridesRaw.slice(2),
            0,
            ...new Array<number>(spatialRank).fill(0),
        ];
        const xBaseStridesRaw: (number | ConcreteValueNode)[] = [
            xStridesRaw[0],
            mulMixed(dimBuilder, cInPerGroup, xStridesRaw[1], `cnd_xgs_${op.id}`),
            0,
            ...new Array<number>(spatialRank).fill(0),
            xStridesRaw[1],
            ...new Array<number>(spatialRank).fill(0),
        ];
        const wPtrStrides: number[] = [
            0,
            cOutPerGroup * wStrides[0],
            wStrides[0],
            ...new Array<number>(spatialRank).fill(0),
            wStrides[1],
            ...wStrides.slice(2),
        ];

        const dimsXCap = captureMixedList(builder, dimsX);
        const pHeadsCap = captureMixedList(builder, pHeads);
        const outDimsCap = captureMixedList(builder, outDims);
        const xStridesCap = captureMixedList(builder, xStridesRaw);
        const outPtrStrides = captureMixedList(builder, outPtrStridesRaw);
        const xBaseStrides = captureMixedList(builder, xBaseStridesRaw);

        // Iteration space: [N, G, cOutG, ...outSpatial, cInG, ...kernelDims]
        const iterDims: (number | ConcreteValueNode)[] = [
            outDimsCap[0],
            group,
            cOutPerGroup,
            ...outDimsCap.slice(2),
            cInPerGroup,
            ...kernelDims,
        ];

        const flatX = canHoistX
            ? ensureInnerValueNode(builder, ensureFlatInput(loopCtx!.outerBuilder, rawX))
            : ensureFlatInput(builder, rawX);
        const flatW = canHoistW
            ? ensureInnerValueNode(builder, ensureFlatInput(loopCtx!.outerBuilder, rawW))
            : ensureFlatInput(builder, rawW);

        let coords: ConcreteValueNode[];
        let flatOutIdx: ConcreteValueNode;
        let xIdx: ConcreteValueNode;
        let wIdx: ConcreteValueNode;

        if (loopCtx && loopCtx.indexingMode === IndexingMode.Pointer) {
            const { counters } = getOrCreateIterationSpaceCounters(
                builder,
                loopCtx,
                valueMap,
                iterDims,
                `cnd_cnt_${op.id}`,
            );
            coords = counters;
            flatOutIdx = buildAguPointer(
                builder,
                loopCtx,
                valueMap,
                iterDims,
                outPtrStrides,
                `cnd_o_${op.id}`,
            );
            xIdx = buildAguPointer(
                builder,
                loopCtx,
                valueMap,
                iterDims,
                xBaseStrides,
                `cnd_x_${op.id}`,
            );
            wIdx = buildAguPointer(
                builder,
                loopCtx,
                valueMap,
                iterDims,
                wPtrStrides,
                `cnd_w_${op.id}`,
            );
        } else {
            coords = decodeMixedRadix(builder, iter, iterDims, `cnd_dec_${op.id}`);
            flatOutIdx = buildLinearIndex(builder, coords, outPtrStrides, `cnd_olin_${op.id}`);
            xIdx = buildLinearIndex(builder, coords, xBaseStrides, `cnd_xlin_${op.id}`);
            wIdx = buildLinearIndex(builder, coords, wPtrStrides, `cnd_wlin_${op.id}`);
        }

        const zeroI64 = builder.createConstant(`cnd_z64_${op.id}`, scalarInt64(0));
        const zeroVal = builder.createConstant(
            `cnd_zval_${op.id}`,
            makeTensorProto(dtype, [], [0]),
        );

        let isValid: ConcreteValueNode | null = null;
        for (let d = 0; d < spatialRank; d++) {
            const oCoord = coords[3 + d];
            const kCoord = coords[3 + spatialRank + 1 + d];
            const sVal = strides[d] ?? 1;
            const pVal = pHeadsCap[d] ?? 0;
            const dilVal = dilations[d] ?? 1;

            let inCoord: ConcreteValueNode =
                sVal === 1
                    ? oCoord
                    : builder.createOp("Mul", [
                          oCoord,
                          builder.createConstant(`cnd_st_${d}_${op.id}`, scalarInt64(sVal)),
                      ])[0];

            const kOff: ConcreteValueNode =
                dilVal === 1
                    ? kCoord
                    : builder.createOp("Mul", [
                          kCoord,
                          builder.createConstant(`cnd_dil_${d}_${op.id}`, scalarInt64(dilVal)),
                      ])[0];

            [inCoord] = builder.createOp("Add", [inCoord, kOff]);
            if (pVal !== 0) {
                const pNode =
                    typeof pVal === "number"
                        ? builder.createConstant(`cnd_p_${d}_${op.id}`, scalarInt64(pVal))
                        : pVal;
                [inCoord] = builder.createOp("Sub", [inCoord, pNode]);
            }

            const dimSpec = dimsXCap[2 + d];
            const dimLimit =
                typeof dimSpec === "number"
                    ? builder.createConstant(`cnd_dim_${d}_${op.id}`, scalarInt64(dimSpec))
                    : dimSpec;
            const [ltZero] = builder.createOp("Less", [inCoord, zeroI64]);
            const [geZero] = builder.createOp("Not", [ltZero]);
            const [ltDim] = builder.createOp("Less", [inCoord, dimLimit]);
            const [dimValid] = builder.createOp("And", [geZero, ltDim]);
            isValid = isValid ? builder.createOp("And", [isValid, dimValid])[0] : dimValid;

            const [safeCoord] = builder.createOp("Where", [dimValid, inCoord, zeroI64]);
            const str = xStridesCap[2 + d];
            const term = mulMixed(builder, safeCoord, str, `cnd_xstr_${d}_${op.id}`);
            if (typeof term !== "number") {
                [xIdx] = builder.createOp("Add", [xIdx, term]);
            } else if (term !== 0) {
                [xIdx] = builder.createOp("Add", [
                    xIdx,
                    builder.createConstant(`cnd_xstrc_${d}_${op.id}`, scalarInt64(term)),
                ]);
            }
        }

        const xVal = gatherScalar(builder, flatX, xIdx);
        const wVal = gatherScalar(builder, flatW, wIdx);

        const [rawProd] = builder.createOp("Mul", [xVal, wVal]);
        const [prod] = builder.createOp("Where", [isValid!, rawProd, zeroVal]);

        const [outUnsq] = builder.createOp("Unsqueeze", [flatOutIdx, axes]);
        const curAcc = gatherScalar(builder, carryNode, flatOutIdx);

        const [newSum] = builder.createOp("Add", [curAcc, prod]);
        const [newSumUnsq] = builder.createOp("Unsqueeze", [newSum, axes]);
        const [nextCarry] = builder.createOp("ScatterElements", [carryNode, outUnsq, newSumUnsq], {
            axis: 0,
        });

        return { resultNode: newSum, nextCarry };
    }
}

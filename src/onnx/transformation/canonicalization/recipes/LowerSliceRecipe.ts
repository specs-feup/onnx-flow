import type OperationNode from "../../../ir/OperationNode.js";
import type { GraphBuilder } from "../../../ir/GraphBuilder.js";
import type { DecompositionRecipe } from "../../Recipe.js";
import type { ConcreteValueNode, ValueNode } from "../../../ir/OnnxTypes.js";
import { DataType } from "../../../ir/OnnxTypes.js";
import { readConstIntegerVectorFromTensorNode, makeTensorProto } from "../../../utils/index.js";
import ConstantNode from "../../../ir/ConstantNode.js";
import TensorNode from "../../../ir/TensorNode.js";

export class LowerSliceRecipe implements DecompositionRecipe {
    public readonly name = "LowerSlice";
    public readonly targetOp = "Slice";
    public readonly exposesControlFlow = false;
    public readonly exposesDataAccess = true;
    public readonly phase = "canonicalization" as const;
    public readonly precision = "exact" as const;
    public readonly priority = 100;
    public readonly shapeSupport = "static" as const;
    public readonly tags = ["constant-bounds"];
    public readonly producedOps = ["Range", "Gather", "Identity"];

    match(op: OperationNode.Class): boolean {
        if (op.type !== "Slice") return false;
        const ins = op.getInputs() ?? [];
        if (ins.length < 3) return false;

        const X = ins[0];
        if (!Array.isArray(X.shape) || X.shape.length === 0) return false;
        const rank = X.shape.length;

        // We only lower if starts, ends, and optional axes/steps are statically known constants
        const readVec = (t: ValueNode) => {
            if (t.is(ConstantNode)) return readConstIntegerVectorFromTensorNode(t.as(ConstantNode));
            if (t.is(TensorNode)) return readConstIntegerVectorFromTensorNode(t.as(TensorNode));
            return undefined;
        };
        const starts = readVec(ins[1]);
        const ends = readVec(ins[2]);
        if (starts === undefined || ends === undefined) return false;

        const axes =
            ins.length > 3 ? readVec(ins[3]) : Array.from({ length: starts.length }, (_, i) => i);
        if (axes === undefined) return false;
        if (ins.length > 4 && readVec(ins[4]) === undefined) return false;

        // Every sliced axis must have a statically known positive dimension so
        // start/end clamping (including negative bounds and INT64_MAX) is exact.
        for (const rawAx of axes) {
            const ax = rawAx < 0 ? rawAx + rank : rawAx;
            if (ax < 0 || ax >= rank) return false;
            const dimVal = X.shape[ax];
            if (typeof dimVal !== "number" || dimVal <= 0) return false;
        }
        return true;
    }

    apply(op: OperationNode.Class, builder: GraphBuilder): void {
        const ins = op.getInputs() as ConcreteValueNode[];
        const X = ins[0];
        const Y = op.getOutputs()[0];

        const rank = X.shape.length;

        const readVec = (idx: number) => {
            if (!(idx in ins)) return undefined;
            const t: ConcreteValueNode = ins[idx];
            if (t.is(ConstantNode)) return readConstIntegerVectorFromTensorNode(t.as(ConstantNode));
            if (t.is(TensorNode)) return readConstIntegerVectorFromTensorNode(t.as(TensorNode));
            return undefined;
        };

        const starts = readVec(1)!;
        const ends = readVec(2)!;
        const rawAxes = readVec(3) ?? Array.from({ length: starts.length }, (_, i) => i);
        const steps = readVec(4) ?? new Array<number>(rawAxes.length).fill(1);

        const slicedSpecs: { ax: number; start: number; end: number; step: number }[] = [];

        for (let i = 0; i < rawAxes.length; i++) {
            const rawAx = rawAxes[i];
            const ax = rawAx < 0 ? rawAx + rank : rawAx;
            if (ax < 0 || ax >= rank) continue;

            const dimVal = X.shape[ax] as number;
            let s = Number(starts[i]);
            let e = Number(ends[i]);
            const stp = Number(steps[i]);

            if (s < 0) s += dimVal;
            if (e < 0) e += dimVal;

            if (stp > 0) {
                s = Math.max(0, Math.min(s, dimVal));
                e = Math.max(0, Math.min(e, dimVal));
            } else {
                s = Math.min(dimVal - 1, Math.max(s, 0));
                e = Math.min(dimVal - 1, Math.max(e, -1));
            }

            if (!(s === 0 && e === dimVal && stp === 1)) {
                slicedSpecs.push({ ax, start: s, end: e, step: stp });
            }
        }

        if (slicedSpecs.length === 0) {
            const id = builder.createOp("Identity", [X])[0];
            builder.replaceAllUsesWith(Y, id);
        } else {
            let curT = X;
            for (const { ax, start, end, step } of slicedSpecs) {
                const cS = builder.createConstant(
                    `Slice_S_${op.id}_${ax}`,
                    makeTensorProto(DataType.INT64, [], [start]),
                );
                const cE = builder.createConstant(
                    `Slice_E_${op.id}_${ax}`,
                    makeTensorProto(DataType.INT64, [], [end]),
                );
                const cStep = builder.createConstant(
                    `Slice_Step_${op.id}_${ax}`,
                    makeTensorProto(DataType.INT64, [], [step]),
                );

                const range = builder.createOp("Range", [cS, cE, cStep])[0];
                curT = builder.createOp("Gather", [curT, range], { axis: ax })[0];
            }
            builder.replaceAllUsesWith(Y, curT);
        }

        builder.removeNode(op);
    }
}

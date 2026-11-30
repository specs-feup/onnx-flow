import type OperationNode from "../../../ir/OperationNode.js";
import type { GraphBuilder } from "../../../ir/GraphBuilder.js";
import type { DecompositionRecipe } from "../../Recipe.js";
import type { ConcreteValueNode, KnownShape } from "../../../ir/OnnxTypes.js";
import { DataType } from "../../../ir/OnnxTypes.js";
import { getIntAttr, makeTensorProto, tryAsConcreteValueNode } from "../../../utils/index.js";

export class LowerDequantizeLinearRecipe implements DecompositionRecipe {
    public readonly name = "LowerDequantizeLinear";
    public readonly targetOp = "DequantizeLinear";
    public readonly exposesControlFlow = false;
    public readonly exposesDataAccess = false;
    public readonly phase = "canonicalization" as const;
    public readonly precision = "exact" as const;
    public readonly priority = 50;
    public readonly shapeSupport = "dynamic" as const;
    public readonly producedOps = ["Cast", "Unsqueeze", "Sub", "Mul"];

    match(op: OperationNode.Class): boolean {
        if (op.type !== "DequantizeLinear") return false;
        const ins = op.getInputs();
        return !!ins && ins.length >= 2 && getIntAttr(op, "block_size", 0) === 0;
    }

    apply(op: OperationNode.Class, builder: GraphBuilder): void {
        const ins = op.getInputs() as ConcreteValueNode[];
        const X = ins[0];
        const S = ins[1];
        const Z = ins.length > 2 ? ins[2] : undefined;
        const Y = op.getOutputs()[0];

        const floatT = [
            DataType.FLOAT,
            DataType.FLOAT16,
            DataType.BFLOAT16,
            DataType.DOUBLE,
        ].includes(Y.literalType as DataType)
            ? (Y.literalType as DataType)
            : DataType.FLOAT;

        // Force output to float
        tryAsConcreteValueNode(Y)!.setLiteralType(floatT);

        // ONNX Default for DequantizeLinear axis is 1
        let axisAttr = getIntAttr(op, "axis", 1);
        const rank = X.shape.length;
        if (axisAttr < 0 && rank > 0) axisAttr += rank;

        // Strictly define expected outputs to bypass inference errors
        const expectedXf = [{ type: floatT, shape: X.shape as KnownShape }];
        const expectedSf = [{ type: floatT, shape: S.shape as KnownShape }];
        const expectedZf = [{ type: floatT, shape: Z ? (Z.shape as KnownShape) : [] }];
        const expectedBroadcast = [{ type: floatT, shape: X.shape as KnownShape }];

        const Xf = builder.createOp("Cast", [X], { to: floatT }, expectedXf)[0];
        const Sf = builder.createOp("Cast", [S], { to: floatT }, expectedSf)[0];
        const Zf = Z
            ? builder.createOp("Cast", [Z], { to: floatT }, expectedZf)[0]
            : builder.createConstant(`DQL_Zzero_${op.id}`, makeTensorProto(floatT, [], [0]));

        let Sx = Sf;
        let Zx = Zf;
        const sRank = S.shape.length;
        const isPerAxis = sRank === 1 && rank > 1 && !(S.shape[0] === 1);

        if (isPerAxis) {
            const axesVals = Array.from({ length: rank }, (_, i) => i).filter(
                (i) => i !== axisAttr,
            );
            const axesConst = builder.createConstant(
                `DQL_axes_${op.id}`,
                makeTensorProto(DataType.INT64, [axesVals.length], axesVals),
            );

            const expectedSUnsq = [
                {
                    type: floatT,
                    shape: Array(rank)
                        .fill(1)
                        .map((_, i) => (i === axisAttr ? (S.shape[0] ?? 1) : 1)),
                },
            ];
            Sx = builder.createOp("Unsqueeze", [Sf, axesConst], {}, expectedSUnsq)[0];

            // Only Unsqueeze Zf if Z was provided as a 1D per-axis vector.
            if (Z !== undefined && Z.shape.length === 1 && !(Z.shape[0] === 1)) {
                Zx = builder.createOp("Unsqueeze", [Zf, axesConst], {}, expectedSUnsq)[0];
            }
        }

        const sub = builder.createOp("Sub", [Xf, Zx], {}, expectedBroadcast)[0];
        const mul = builder.createOp("Mul", [sub, Sx], {}, expectedBroadcast)[0];

        builder.replaceAllUsesWith(Y, mul);
        builder.removeNode(op);
    }
}

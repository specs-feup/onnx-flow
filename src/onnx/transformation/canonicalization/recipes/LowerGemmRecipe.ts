import type OperationNode from "../../../ir/OperationNode.js";
import type { GraphBuilder } from "../../../ir/GraphBuilder.js";
import type { DecompositionRecipe } from "../../Recipe.js";
import type { ConcreteValueNode, KnownShape } from "../../../ir/OnnxTypes.js";
import { DataType } from "../../../ir/OnnxTypes.js";
import { getFloatAttr, getIntAttr, makeTensorProto } from "../../../utils/index.js";

export class LowerGemmRecipe implements DecompositionRecipe {
    public readonly name = "LowerGemm";
    public readonly targetOp = "Gemm";
    public readonly exposesControlFlow = false;
    public readonly exposesDataAccess = false;
    public readonly phase = "canonicalization" as const;
    public readonly precision = "exact" as const;
    public readonly priority = 50;
    public readonly shapeSupport = "dynamic" as const;
    public readonly producedOps = ["Transpose", "MatMul", "Mul", "Add"];

    match(op: OperationNode.Class): boolean {
        return op.type === "Gemm";
    }

    apply(op: OperationNode.Class, builder: GraphBuilder): void {
        const ins = op.getInputs() as (ConcreteValueNode | undefined)[];
        const A = ins[0]!;
        const B = ins[1]!;
        const C = ins.length > 2 ? ins[2] : undefined;
        const Y = op.getOutputs()[0];

        const alpha = getFloatAttr(op, "alpha", 1.0);
        const beta = getFloatAttr(op, "beta", 1.0);
        const transA = getIntAttr(op, "transA", 0) === 1;
        const transB = getIntAttr(op, "transB", 0) === 1;

        const dtypeLeft = (A.literalType as DataType | undefined) ?? DataType.FLOAT;
        const dtypeRight = C ? (C.literalType as DataType) : dtypeLeft;

        let A_in = A;
        let B_in = B;

        if (transA) {
            A_in = builder.createOp("Transpose", [A_in], { perm: [1, 0] })[0];
        }
        if (transB) {
            B_in = builder.createOp("Transpose", [B_in], { perm: [1, 0] })[0];
        }

        const yShape = Y.shape as KnownShape | undefined;
        const outDtype: DataType = (Y.literalType as DataType | undefined) ?? dtypeLeft;
        const finalExpected: { type: DataType; shape?: KnownShape }[] | undefined =
            Array.isArray(yShape) && yShape.length > 0
                ? [{ type: outDtype, shape: yShape }]
                : undefined;
        const hasBias = C !== undefined && beta !== 0.0;
        const hasAlpha = alpha !== 1.0;

        // Base MatMul
        let left = builder.createOp(
            "MatMul",
            [A_in, B_in],
            {},
            !hasAlpha && !hasBias ? finalExpected : undefined,
        )[0];

        // Apply alpha scaling
        if (hasAlpha) {
            const aC = builder.createConstant(
                `Gemm_alpha_${op.id}`,
                makeTensorProto(dtypeLeft, [], [alpha]),
            );
            left = builder.createOp("Mul", [left, aC], {}, !hasBias ? finalExpected : undefined)[0];
        }

        // Apply beta * C addition
        if (hasBias) {
            let cTerm = C;
            if (beta !== 1.0) {
                const bC = builder.createConstant(
                    `Gemm_beta_${op.id}`,
                    makeTensorProto(dtypeRight, [], [beta]),
                );
                cTerm = builder.createOp("Mul", [C, bC])[0];
            }
            left = builder.createOp("Add", [left, cTerm], {}, finalExpected)[0];
        }

        // Safely replace Y and clean up
        builder.replaceAllUsesWith(Y, left);
        builder.removeNode(op);
    }
}

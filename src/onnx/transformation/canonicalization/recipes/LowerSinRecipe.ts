import type OperationNode from "../../../ir/OperationNode.js";
import type { GraphBuilder } from "../../../ir/GraphBuilder.js";
import type { DecompositionRecipe } from "../../Recipe.js";
import type { ConcreteValueNode, KnownShape } from "../../../ir/OnnxTypes.js";
import { DataType } from "../../../ir/OnnxTypes.js";
import { makeTensorProto } from "../../../utils/index.js";

export class LowerSinRecipe implements DecompositionRecipe {
    public readonly name = "LowerSin";
    public readonly targetOp = "Sin";
    public readonly exposesControlFlow = false;
    public readonly exposesDataAccess = false;
    public readonly phase = "canonicalization" as const;
    public readonly precision = "approximation" as const;
    public readonly priority = 40;
    public readonly shapeSupport = "dynamic" as const;
    public readonly tags = ["series"];
    public readonly producedOps = ["Add", "Sub", "Mul", "Div"];

    private readonly ITERATIONS = 10;

    match(op: OperationNode.Class): boolean {
        return op.type === "Sin";
    }

    apply(op: OperationNode.Class, builder: GraphBuilder): void {
        const ins = op.getInputs() as ConcreteValueNode[];
        const A = ins[0];
        const Y = op.getOutputs()[0];

        const dtype =
            (A.literalType as DataType | undefined) ??
            (Y.literalType as DataType | undefined) ??
            DataType.FLOAT;

        const Yshape: KnownShape | undefined = Y.shape as KnownShape | undefined;
        const outShape = (Yshape ?? A.shape) as KnownShape;

        const output = [{ type: dtype, shape: outShape }];

        // x^2
        const x2 = builder.createOp("Mul", [A, A], {}, output)[0];

        // first term = x
        let currentTerm: ConcreteValueNode = A;
        let currentSum: ConcreteValueNode = A;

        // N starts 1 and increments by 2
        for (let n = 1; n < this.ITERATIONS * 2; n += 2) {
            const denominator = (n + 1) * (n + 2);

            const denomConst = builder.createConstant(
                `sin_denom_${op.id}_${n}`,
                makeTensorProto(dtype, [], [denominator]),
            );

            const mulTerm = builder.createOp("Mul", [currentTerm, x2], {}, output)[0];
            const nextTerm = builder.createOp("Div", [mulTerm, denomConst], {}, output)[0];

            // Alternate adding and subtracting
            if (((n + 1) / 2) % 2 === 1) {
                currentSum = builder.createOp("Sub", [currentSum, nextTerm], {}, output)[0];
            } else {
                currentSum = builder.createOp("Add", [currentSum, nextTerm], {}, output)[0];
            }

            currentTerm = nextTerm;
        }

        builder.replaceAllUsesWith(Y, currentSum);
        builder.removeNode(op);
    }
}

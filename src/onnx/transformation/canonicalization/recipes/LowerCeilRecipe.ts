import type OperationNode from "../../../ir/OperationNode.js";
import type { GraphBuilder } from "../../../ir/GraphBuilder.js";
import type { DecompositionRecipe } from "../../Recipe.js";
import type { ConcreteValueNode, KnownShape } from "../../../ir/OnnxTypes.js";
import { DataType } from "../../../ir/OnnxTypes.js";

export class LowerCeilRecipe implements DecompositionRecipe {
    public readonly name = "LowerCeil";
    public readonly targetOp = "Ceil";
    public readonly exposesControlFlow = false;
    public readonly exposesDataAccess = false;
    public readonly phase = "canonicalization" as const;
    public readonly precision = "exact" as const;
    public readonly priority = 50;
    public readonly shapeSupport = "dynamic" as const;
    public readonly producedOps = ["Neg", "Floor"];

    match(op: OperationNode.Class): boolean {
        return op.type === "Ceil";
    }

    apply(op: OperationNode.Class, builder: GraphBuilder): void {
        const ins = op.getInputs() as ConcreteValueNode[];
        const A = ins[0];
        const Y = op.getOutputs()[0];

        const dtype =
            (Y.literalType as DataType | undefined) ??
            (A.literalType as DataType | undefined) ??
            DataType.FLOAT;

        const Yshape: KnownShape | undefined = Y.shape as KnownShape | undefined;
        const outShape = (Yshape ?? A.shape) as KnownShape;

        const output = [{ type: dtype, shape: outShape }];

        // Neg(Floor(Neg(A)))
        const NegA = builder.createOp("Neg", [A], {}, output)[0];
        const FloorNegA = builder.createOp("Floor", [NegA], {}, output)[0];
        const NegFloor = builder.createOp("Neg", [FloorNegA], {}, output)[0];

        builder.replaceAllUsesWith(Y, NegFloor);
        builder.removeNode(op);
    }
}

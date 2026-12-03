import type OperationNode from "../../../ir/OperationNode.js";
import type { GraphBuilder } from "../../../ir/GraphBuilder.js";
import type { DecompositionRecipe } from "../../Recipe.js";
import type { ConcreteValueNode, KnownShape } from "../../../ir/OnnxTypes.js";
import { DataType } from "../../../ir/OnnxTypes.js";

export class LowerPowRecipe implements DecompositionRecipe {
    public readonly name = "LowerPow";
    public readonly targetOp = "Pow";
    public readonly exposesControlFlow = false;
    public readonly exposesDataAccess = false;
    public readonly phase = "canonicalization" as const;
    public readonly precision = "exact" as const;
    public readonly priority = 50;
    public readonly shapeSupport = "dynamic" as const;
    public readonly tags = ["positive-domain"];
    public readonly producedOps = ["Mul", "Exp", "Log"];

    match(op: OperationNode.Class): boolean {
        return op.type === "Pow";
    }

    apply(op: OperationNode.Class, builder: GraphBuilder): void {
        const ins = op.getInputs() as ConcreteValueNode[];
        const A = ins[0];
        const B = ins[1];
        const Y = op.getOutputs()[0];

        const dtype =
            (Y.literalType as DataType | undefined) ??
            (A.literalType as DataType | undefined) ??
            DataType.FLOAT;

        const Yshape: KnownShape | undefined = Y.shape as KnownShape | undefined;
        const outShape = (Yshape ?? A.shape) as KnownShape;

        const output = [{ type: dtype, shape: outShape }];

        // Mul (B , Log (A) )
        const LogA = builder.createOp("Log", [A], {}, output)[0];
        const MulOut = builder.createOp("Mul", [B, LogA], {}, output)[0];

        // Exp ( MulOut )
        const ExpOut = builder.createOp("Exp", [MulOut], {}, output)[0];

        builder.replaceAllUsesWith(Y, ExpOut);
        builder.removeNode(op);
    }
}

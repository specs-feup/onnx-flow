import type OperationNode from "../../../ir/OperationNode.js";
import type { GraphBuilder } from "../../../ir/GraphBuilder.js";
import type { DecompositionRecipe } from "../../Recipe.js";
import type { ConcreteValueNode, KnownShape } from "../../../ir/OnnxTypes.js";
import { DataType } from "../../../ir/OnnxTypes.js";

export class LowerLessOrEqualRecipe implements DecompositionRecipe {
    public readonly name = "LowerLessOrEqual";
    public readonly targetOp = "LessOrEqual";
    public readonly exposesControlFlow = false;
    public readonly exposesDataAccess = false;
    public readonly phase = "canonicalization" as const;
    public readonly precision = "exact" as const;
    public readonly priority = 50;
    public readonly shapeSupport = "dynamic" as const;
    public readonly producedOps = ["GreaterOrEqual"];

    match(op: OperationNode.Class): boolean {
        if (op.type !== "LessOrEqual") return false;

        const ins = op.getInputs();
        if (!ins || ins.length < 2) return false;

        return true;
    }

    apply(op: OperationNode.Class, builder: GraphBuilder): void {
        const ins = op.getInputs() as ConcreteValueNode[];
        const A = ins[0];
        const B = ins[1];
        const Y = op.getOutputs()[0];

        //Expected output type is BOOL
        const OutType = DataType.BOOL;
        const Yshape: KnownShape | undefined = Y.shape as KnownShape | undefined;
        const OutShape = (Yshape ?? A.shape) as KnownShape;
        const Output = [{ type: OutType, shape: OutShape }];

        // Compare B >= A
        const GreaterOrEqualOut = builder.createOp("GreaterOrEqual", [B, A], {}, Output)[0];

        builder.replaceAllUsesWith(Y, GreaterOrEqualOut);
        builder.removeNode(op);
    }
}

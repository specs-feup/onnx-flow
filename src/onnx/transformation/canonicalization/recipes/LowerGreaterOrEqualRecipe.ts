import type OperationNode from "../../../ir/OperationNode.js";
import type { GraphBuilder } from "../../../ir/GraphBuilder.js";
import type { DecompositionRecipe } from "../../Recipe.js";
import type { ConcreteValueNode, KnownShape } from "../../../ir/OnnxTypes.js";
import { DataType } from "../../../ir/OnnxTypes.js";

export class LowerGreaterOrEqualRecipe implements DecompositionRecipe {
    public readonly name = "LowerGreaterOrEqual";
    public readonly targetOp = "GreaterOrEqual";
    public readonly exposesControlFlow = false;
    public readonly exposesDataAccess = false;
    public readonly phase = "canonicalization" as const;
    public readonly precision = "exact" as const;
    public readonly priority = 50;
    public readonly shapeSupport = "dynamic" as const;
    public readonly producedOps = ["Greater", "Equal", "Or"];

    match(op: OperationNode.Class): boolean {
        if (op.type !== "GreaterOrEqual") return false;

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

        // 1. Compare A > B
        const GreaterOut = builder.createOp("Greater", [A, B], {}, Output)[0];

        // 2. Compare A == B
        const EqualOut = builder.createOp("Equal", [A, B], {}, Output)[0];

        // 3. OR
        // Create the OR operation
        const OrOut = builder.createOp("Or", [GreaterOut, EqualOut], {}, Output)[0];

        builder.replaceAllUsesWith(Y, OrOut);
        builder.removeNode(op);
    }
}

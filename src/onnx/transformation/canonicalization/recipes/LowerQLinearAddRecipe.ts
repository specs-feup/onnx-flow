import type OperationNode from "../../../ir/OperationNode.js";
import type { GraphBuilder } from "../../../ir/GraphBuilder.js";
import type { DecompositionRecipe } from "../../Recipe.js";
import type { ConcreteValueNode, KnownShape } from "../../../ir/OnnxTypes.js";
import type { DataType } from "../../../ir/OnnxTypes.js";

/**
 * Lowers `com.microsoft::QLinearAdd(A, A_scale, A_zp, B, B_scale, B_zp, C_scale, C_zp)`
 * into standard `DequantizeLinear(A) + DequantizeLinear(B) -> QuantizeLinear`.
 */
export class LowerQLinearAddRecipe implements DecompositionRecipe {
    public readonly name = "LowerQLinearAdd";
    public readonly targetOp = "QLinearAdd";
    public readonly exposesControlFlow = false;
    public readonly exposesDataAccess = false;
    public readonly phase = "canonicalization" as const;
    public readonly precision = "exact" as const;
    public readonly priority = 50;
    public readonly shapeSupport = "dynamic" as const;
    public readonly producedOps = ["DequantizeLinear", "Add", "QuantizeLinear"];

    match(op: OperationNode.Class): boolean {
        return op.type === "QLinearAdd" && (op.getInputs()?.length ?? 0) >= 8;
    }

    apply(op: OperationNode.Class, builder: GraphBuilder): void {
        const [a, aScale, aZp, b, bScale, bZp, cScale, cZp] = op.getInputs() as ConcreteValueNode[];
        const Y = op.getOutputs()[0];

        const floatDtype = aScale.literalType as DataType;
        const outDtype = (Y.literalType || cZp.literalType) as DataType;
        const outShape = (
            Array.isArray(Y.shape) && Y.shape.length > 0 ? Y.shape : a.shape
        ) as KnownShape;

        const [aF] = builder.createOp("DequantizeLinear", [a, aScale, aZp], {}, [
            { type: floatDtype, shape: a.shape as KnownShape },
        ]);
        const [bF] = builder.createOp("DequantizeLinear", [b, bScale, bZp], {}, [
            { type: floatDtype, shape: b.shape as KnownShape },
        ]);
        const [addF] = builder.createOp("Add", [aF, bF], {}, [
            { type: floatDtype, shape: outShape },
        ]);
        const [out] = builder.createOp("QuantizeLinear", [addF, cScale, cZp], {}, [
            { type: outDtype, shape: outShape },
        ]);

        builder.replaceAllUsesWith(Y, out);
        builder.removeNode(op);
    }
}

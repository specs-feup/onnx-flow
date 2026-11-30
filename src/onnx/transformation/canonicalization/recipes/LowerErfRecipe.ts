import type OperationNode from "../../../ir/OperationNode.js";
import type { GraphBuilder } from "../../../ir/GraphBuilder.js";
import type { DecompositionRecipe } from "../../Recipe.js";
import type { ConcreteValueNode, KnownShape } from "../../../ir/OnnxTypes.js";
import { DataType } from "../../../ir/OnnxTypes.js";
import { makeTensorProto } from "../../../utils/index.js";

export class LowerErfRecipe implements DecompositionRecipe {
    public readonly name = "LowerErf";
    public readonly targetOp = "Erf";
    public readonly exposesControlFlow = false;
    public readonly exposesDataAccess = false;
    public readonly phase = "canonicalization" as const;
    public readonly precision = "approximation" as const;
    public readonly priority = 50;
    public readonly shapeSupport = "dynamic" as const;
    public readonly tags = ["abramowitz-stegun", "horner", "range-clamped"];
    public readonly producedOps = [
        "Less",
        "Greater",
        "Where",
        "Add",
        "Sub",
        "Mul",
        "Reciprocal",
        "Exp",
    ];

    match(op: OperationNode.Class): boolean {
        return op.type === "Erf";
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

        const outMeta = [{ type: dtype, shape: outShape }];
        const boolMeta = [{ type: DataType.BOOL, shape: outShape }];

        const c = (tag: string, val: number) =>
            builder.createConstant(`erf_${tag}_${op.id}`, makeTensorProto(dtype, [], [val]));

        // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7 over all real x):
        //   erf(x) = sign(x) * (1 - poly(t) * exp(-|x|^2)),  t = 1 / (1 + p * |x|)
        // Clamp |x| <= 6.0 (where erf(6) = 1.0 to full FP32/FP64 precision) to keep
        // Reciprocal and Exp strictly within finite range even for huge inputs.
        const zero = c("zero", 0.0);
        const one = c("one", 1.0);
        const negOne = c("neg1", -1.0);
        const maxAx = c("max_ax", 6.0);
        const pConst = c("p", 0.3275911);
        const a1 = c("a1", 0.254829592);
        const a2 = c("a2", -0.284496736);
        const a3 = c("a3", 1.421413741);
        const a4 = c("a4", -1.453152027);
        const a5 = c("a5", 1.061405429);

        const [isNeg] = builder.createOp("Less", [A, zero], {}, boolMeta);
        const [sign] = builder.createOp("Where", [isNeg, negOne, one], {}, outMeta);
        const [absX] = builder.createOp("Mul", [A, sign], {}, outMeta);
        const [aboveMax] = builder.createOp("Greater", [absX, maxAx], {}, boolMeta);
        const [ax] = builder.createOp("Where", [aboveMax, maxAx, absX], {}, outMeta);

        // t = Reciprocal(1 + p * ax)
        const [pAx] = builder.createOp("Mul", [pConst, ax], {}, outMeta);
        const [denom] = builder.createOp("Add", [one, pAx], {}, outMeta);
        const [t] = builder.createOp("Reciprocal", [denom], {}, outMeta);

        // Horner polynomial: ((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t
        let poly: ConcreteValueNode = a5;
        for (const coeff of [a4, a3, a2, a1]) {
            const [pt] = builder.createOp("Mul", [poly, t], {}, outMeta);
            [poly] = builder.createOp("Add", [pt, coeff], {}, outMeta);
        }
        const [polyT] = builder.createOp("Mul", [poly, t], {}, outMeta);

        // exp(-ax^2)
        const [ax2] = builder.createOp("Mul", [ax, ax], {}, outMeta);
        const [negAx2] = builder.createOp("Mul", [negOne, ax2], {}, outMeta);
        const [expTerm] = builder.createOp("Exp", [negAx2], {}, outMeta);

        // sign * (1 - polyT * exp(-ax^2))
        const [prod] = builder.createOp("Mul", [polyT, expTerm], {}, outMeta);
        const [oneMinus] = builder.createOp("Sub", [one, prod], {}, outMeta);
        const [erfApprox] = builder.createOp("Mul", [sign, oneMinus], {}, outMeta);

        builder.replaceAllUsesWith(Y, erfApprox);
        builder.removeNode(op);
    }
}

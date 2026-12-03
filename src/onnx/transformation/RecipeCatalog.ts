// Loop Lowering Recipes
import { LowerMatMulRecipe } from "./loop-lowering/recipes/LowerMatMulRecipe.js";
import { LowerCoalescedMatMulRecipe } from "./loop-lowering/recipes/LowerCoalescedMatMulRecipe.js";
import { LowerConvRecipe } from "./loop-lowering/recipes/LowerConvRecipe.js";
import { LowerElementWiseRecipe } from "./loop-lowering/recipes/LowerElementWiseRecipe.js";
import { LowerRangeRecipe } from "./loop-lowering/recipes/LowerRangeRecipe.js";
import { LowerReductionRecipe } from "./loop-lowering/recipes/LowerReductionRecipe.js";
import { LowerTransposeRecipe } from "./loop-lowering/recipes/LowerTransposeRecipe.js";
import { LowerConvTransposeRecipe } from "./loop-lowering/recipes/LowerConvTransposeRecipe.js";
import { LowerCumSumRecipe } from "./loop-lowering/recipes/LowerCumSumRecipe.js";
import { LowerGatherElementsRecipe } from "./loop-lowering/recipes/LowerGatherElementsRecipe.js";
import { LowerGatherNDRecipe } from "./loop-lowering/recipes/LowerGatherNDRecipe.js";
import { LowerScatterNDRecipe } from "./loop-lowering/recipes/LowerScatterNDRecipe.js";
import { LowerMaxPoolRecipe } from "./loop-lowering/recipes/LowerMaxPoolRecipe.js";
import { LowerResizeRecipe } from "./loop-lowering/recipes/LowerResizeRecipe.js";
import { LowerReverseSequenceRecipe } from "./loop-lowering/recipes/LowerReverseSequenceRecipe.js";
import { LowerAveragePoolLoopRecipe } from "./loop-lowering/recipes/LowerAveragePoolLoopRecipe.js";
import { LowerConvNDRecipe } from "./loop-lowering/recipes/LowerConvNDRecipe.js";
import { LowerSliceLoopRecipe } from "./loop-lowering/recipes/LowerSliceLoopRecipe.js";
import { LowerPadLoopRecipe } from "./loop-lowering/recipes/LowerPadLoopRecipe.js";
import { LowerTileLoopRecipe } from "./loop-lowering/recipes/LowerTileLoopRecipe.js";
import { LowerOneHotLoopRecipe } from "./loop-lowering/recipes/LowerOneHotLoopRecipe.js";
import { LowerDynamicReductionRecipe } from "./loop-lowering/recipes/LowerDynamicReductionRecipe.js";
import { LowerResizeCubicRecipe } from "./loop-lowering/recipes/LowerResizeCubicRecipe.js";
import { LowerDynamicBatchedMatMulRecipe } from "./loop-lowering/recipes/LowerDynamicBatchedMatMulRecipe.js";
import { LowerConcatLoopRecipe } from "./loop-lowering/recipes/LowerConcatLoopRecipe.js";
import { LowerSoftmaxLoopRecipe } from "./loop-lowering/recipes/LowerSoftmaxLoopRecipe.js";
import { LowerLayerNormLoopRecipe } from "./loop-lowering/recipes/LowerLayerNormLoopRecipe.js";
import { LowerLogSoftmaxLoopRecipe } from "./loop-lowering/recipes/LowerLogSoftmaxLoopRecipe.js";
import { LowerRMSNormLoopRecipe } from "./loop-lowering/recipes/LowerRMSNormLoopRecipe.js";
import { LowerDetLoopRecipe } from "./loop-lowering/recipes/LowerDetLoopRecipe.js";
import { LowerTopKScalarLoopRecipe } from "./loop-lowering/recipes/LowerTopKScalarLoopRecipe.js";

// Canonicalization Recipes
import { LowerSoftmaxRecipe } from "./canonicalization/recipes/LowerSoftmaxRecipe.js";
import { LowerGemmRecipe } from "./canonicalization/recipes/LowerGemmRecipe.js";
import { LowerSliceRecipe } from "./canonicalization/recipes/LowerSliceRecipe.js";
import { LowerReluRecipe } from "./canonicalization/recipes/LowerReluRecipe.js";
import { LowerSubRecipe } from "./canonicalization/recipes/LowerSubRecipe.js";
import { LowerPadRecipe } from "./canonicalization/recipes/LowerPadRecipe.js";
import { LowerExpandRecipe } from "./canonicalization/recipes/LowerExpandRecipe.js";
import { LowerConcatRecipe } from "./canonicalization/recipes/LowerConcatRecipe.js";
import { LowerClipRecipe } from "./canonicalization/recipes/LowerClipRecipe.js";
import { LowerAveragePoolRecipe } from "./canonicalization/recipes/LowerAveragePoolRecipe.js";
import { LowerQuantizeLinearRecipe } from "./canonicalization/recipes/LowerQuantizeLinearRecipe.js";
import { LowerDequantizeLinearRecipe } from "./canonicalization/recipes/LowerDequantizeLinearRecipe.js";
import { LowerGroupNormalizationRecipe } from "./canonicalization/recipes/LowerGroupNormalizationRecipe.js";
import { LowerAbsRecipe } from "./canonicalization/recipes/LowerAbsRecipe.js";
import { LowerInstanceNormalizationRecipe } from "./canonicalization/recipes/LowerInstanceNormalizationRecipe.js";
import { LowerLayerNormalizationRecipe } from "./canonicalization/recipes/LowerLayerNormalizationRecipe.js";
import { LowerBatchNormalizationRecipe } from "./canonicalization/recipes/LowerBatchNormalizationRecipe.js";
import { LowerSignRecipe } from "./canonicalization/recipes/LowerSignRecipe.js";
import { LowerErfRecipe } from "./canonicalization/recipes/LowerErfRecipe.js";
import { LowerAcoshRecipe } from "./canonicalization/recipes/LowerAcoshRecipe.js";
import { LowerAcosRecipe } from "./canonicalization/recipes/LowerAcosRecipe.js";
import { LowerAsinhRecipe } from "./canonicalization/recipes/LowerAsinhRecipe.js";
import { LowerAsinRecipe } from "./canonicalization/recipes/LowerAsinRecipe.js";
import { LowerAtanhRecipe } from "./canonicalization/recipes/LowerAtanhRecipe.js";
import { LowerAtanRecipe } from "./canonicalization/recipes/LowerAtanRecipe.js";
import { LowerCeilRecipe } from "./canonicalization/recipes/LowerCeilRecipe.js";
import { LowerCeluRecipe } from "./canonicalization/recipes/LowerCeluRecipe.js";
import { LowerCoshRecipe } from "./canonicalization/recipes/LowerCoshRecipe.js";
import { LowerCosRecipe } from "./canonicalization/recipes/LowerCosRecipe.js";
import { LowerDivRecipe } from "./canonicalization/recipes/LowerDivRecipe.js";
import { LowerDivByConstantRecipe } from "./canonicalization/recipes/LowerDivByConstantRecipe.js";
import { LowerDivByExactPowerOfTwoRecipe } from "./canonicalization/recipes/LowerDivByExactPowerOfTwoRecipe.js";
import { LowerEluRecipe } from "./canonicalization/recipes/LowerEluRecipe.js";
import { LowerHardSigmoidRecipe } from "./canonicalization/recipes/LowerHardSigmoidRecipe.js";
import { LowerIsInfRecipe } from "./canonicalization/recipes/LowerIsInfRecipe.js";
import { LowerIsNanRecipe } from "./canonicalization/recipes/LowerIsNanRecipe.js";
import { LowerLeakyReluRecipe } from "./canonicalization/recipes/LowerLeakyReluRecipe.js";
import { LowerLogRecipe } from "./canonicalization/recipes/LowerLogRecipe.js";
import { LowerMishRecipe } from "./canonicalization/recipes/LowerMishRecipe.js";
import { LowerModRecipe } from "./canonicalization/recipes/LowerModRecipe.js";
import { LowerNotRecipe } from "./canonicalization/recipes/LowerNotRecipe.js";
import { LowerPowRecipe } from "./canonicalization/recipes/LowerPowRecipe.js";
import { LowerPowSmallIntRecipe } from "./canonicalization/recipes/LowerPowSmallIntRecipe.js";
import { LowerConv1x1ToMatMulRecipe } from "./canonicalization/recipes/LowerConv1x1ToMatMulRecipe.js";
import { LowerRoundAddRecipe } from "./canonicalization/recipes/LowerRoundAddRecipe.js";
import { LowerRoundStepRecipe } from "./canonicalization/recipes/LowerRoundStepRecipe.js";
import { LowerSeluRecipe } from "./canonicalization/recipes/LowerSeluRecipe.js";
import { LowerSigmoidRecipe } from "./canonicalization/recipes/LowerSigmoidRecipe.js";
import { LowerSinhRecipe } from "./canonicalization/recipes/LowerSinhRecipe.js";
import { LowerSinRecipe } from "./canonicalization/recipes/LowerSinRecipe.js";
import { LowerSoftplusRecipe } from "./canonicalization/recipes/LowerSoftplusRecipe.js";
import { LowerSoftsignRecipe } from "./canonicalization/recipes/LowerSoftsignRecipe.js";
import { LowerSqrtRecipe } from "./canonicalization/recipes/LowerSqrtRecipe.js";
import { LowerTanhDivRecipe } from "./canonicalization/recipes/LowerTanhDivRecipe.js";
import { LowerTanhSigmoidRecipe } from "./canonicalization/recipes/LowerTanhSigmoidRecipe.js";
import { LowerTanRecipe } from "./canonicalization/recipes/LowerTanRecipe.js";
import { LowerOrRecipe } from "./canonicalization/recipes/LowerOrRecipe.js";
import { LowerGreaterOrEqualRecipe } from "./canonicalization/recipes/LowerGreaterOrEqualRecipe.js";
import { LowerLessRecipe } from "./canonicalization/recipes/LowerLessRecipe.js";
import { LowerLessOrEqualRecipe } from "./canonicalization/recipes/LowerLessOrEqualRecipe.js";
import { LowerMinRecipe } from "./canonicalization/recipes/LowerMinRecipe.js";
import { LowerMaxRecipe } from "./canonicalization/recipes/LowerMaxRecipe.js";
import { LowerFloorRecipe } from "./canonicalization/recipes/LowerFloorRecipe.js";
import { LowerNegRecipe } from "./canonicalization/recipes/LowerNegRecipe.js";
import { LowerReciprocalRecipe } from "./canonicalization/recipes/LowerReciprocalRecipe.js";
import { LowerExpRecipe } from "./canonicalization/recipes/LowerExpRecipe.js";
import { LowerCosPCRecipe } from "./canonicalization/recipes/LowerCosPCRecipe.js";
import { LowerSinPCRecipe } from "./canonicalization/recipes/LowerSinPCRecipe.js";
import { LowerLogPCRecipe } from "./canonicalization/recipes/LowerLogPCRecipe.js";
import { LowerSqrtPCRecipe } from "./canonicalization/recipes/LowerSqrtPCRecipe.js";
import { LowerCastLikeRecipe } from "./canonicalization/recipes/LowerCastLikeRecipe.js";
import { LowerMeanRecipe } from "./canonicalization/recipes/LowerMeanRecipe.js";
import { LowerSumRecipe } from "./canonicalization/recipes/LowerSumRecipe.js";
import { LowerBinarizerRecipe } from "./canonicalization/recipes/LowerBinarizerRecipe.js";
import { LowerDynamicQuantizeLinearRecipe } from "./canonicalization/recipes/LowerDynamicQuantizeLinearRecipe.js";
import { LowerGeluRecipe } from "./canonicalization/recipes/LowerGeluRecipe.js";
import { LowerHardSwishRecipe } from "./canonicalization/recipes/LowerHardSwishRecipe.js";
import { LowerPReluRecipe } from "./canonicalization/recipes/LowerPReluRecipe.js";
import { LowerShrinkRecipe } from "./canonicalization/recipes/LowerShrinkRecipe.js";
import { LowerThresholdedReluRecipe } from "./canonicalization/recipes/LowerThresholdedReluRecipe.js";
import { LowerConvIntegerRecipe } from "./canonicalization/recipes/LowerConvIntegerRecipe.js";
import { LowerEyeLikeRecipe } from "./canonicalization/recipes/LowerEyeLikeRecipe.js";
import { LowerFlattenRecipe } from "./canonicalization/recipes/LowerFlattenRecipe.js";
import { LowerGlobalAveragePoolRecipe } from "./canonicalization/recipes/LowerGlobalAveragePoolRecipe.js";
import { LowerGlobalLpPoolRecipe } from "./canonicalization/recipes/LowerGlobalLpPoolRecipe.js";
import { LowerGlobalMaxPoolRecipe } from "./canonicalization/recipes/LowerGlobalMaxPoolRecipe.js";
import { LowerHardmaxRecipe } from "./canonicalization/recipes/LowerHardmaxRecipe.js";
import { LowerLogSoftmaxRecipe } from "./canonicalization/recipes/LowerLogSoftmaxRecipe.js";
import { LowerLpNormalizationRecipe } from "./canonicalization/recipes/LowerLpNormalizationRecipe.js";
import { LowerMatMulIntegerRecipe } from "./canonicalization/recipes/LowerMatMulIntegerRecipe.js";
import { LowerOneHotRecipe } from "./canonicalization/recipes/LowerOneHotRecipe.js";
import { LowerQLinearAddRecipe } from "./canonicalization/recipes/LowerQLinearAddRecipe.js";
import { LowerQLinearConvRecipe } from "./canonicalization/recipes/LowerQLinearConvRecipe.js";
import { LowerQLinearMatMulRecipe } from "./canonicalization/recipes/LowerQLinearMatMulRecipe.js";
import { LowerSplitRecipe } from "./canonicalization/recipes/LowerSplitRecipe.js";
import { LowerTileRecipe } from "./canonicalization/recipes/LowerTileRecipe.js";
import { LowerTriluRecipe } from "./canonicalization/recipes/LowerTriluRecipe.js";
import { LowerLpPoolRecipe } from "./canonicalization/recipes/LowerLpPoolRecipe.js";
import { LowerNegativeLogLikelihoodLossRecipe } from "./canonicalization/recipes/LowerNegativeLogLikelihoodLossRecipe.js";
import { LowerSoftmaxCrossEntropyLossRecipe } from "./canonicalization/recipes/LowerSoftmaxCrossEntropyLossRecipe.js";
import { LowerScanRecipe } from "./canonicalization/recipes/LowerScanRecipe.js";
import { LowerRNNRecipe } from "./canonicalization/recipes/LowerRNNRecipe.js";
import { LowerGRURecipe } from "./canonicalization/recipes/LowerGRURecipe.js";
import { LowerLSTMRecipe } from "./canonicalization/recipes/LowerLSTMRecipe.js";
import { LowerScatterRecipe } from "./canonicalization/recipes/LowerScatterRecipe.js";
import {
    LowerArgMaxRecipe,
    LowerArgMinRecipe,
} from "./canonicalization/recipes/LowerArgMinMaxRecipe.js";
import { LowerTopKRecipe } from "./canonicalization/recipes/LowerTopKRecipe.js";
import { LowerEinsumRecipe } from "./canonicalization/recipes/LowerEinsumRecipe.js";
import { LowerDetRecipe } from "./canonicalization/recipes/LowerDetRecipe.js";
import { LowerRNNLoopRecipe } from "./canonicalization/recipes/LowerRNNLoopRecipe.js";
import { LowerGRULoopRecipe } from "./canonicalization/recipes/LowerGRULoopRecipe.js";
import { LowerLSTMLoopRecipe } from "./canonicalization/recipes/LowerLSTMLoopRecipe.js";
import { LowerSplitDynamicRecipe } from "./canonicalization/recipes/LowerSplitDynamicRecipe.js";
import {
    LowerVariadicMaxRecipe,
    LowerVariadicMinRecipe,
} from "./canonicalization/recipes/LowerVariadicMinMaxRecipe.js";
import {
    LowerArgMaxLoopRecipe,
    LowerArgMinLoopRecipe,
} from "./canonicalization/recipes/LowerArgMinMaxLoopRecipe.js";
import { LowerTopKLoopRecipe } from "./canonicalization/recipes/LowerTopKLoopRecipe.js";
import { LowerMaxPoolWithIndicesRecipe } from "./canonicalization/recipes/LowerMaxPoolWithIndicesRecipe.js";
import { LowerLpNormalizationGeneralRecipe } from "./canonicalization/recipes/LowerLpNormalizationGeneralRecipe.js";
import { LowerQuantizeLinearExtendedRecipe } from "./canonicalization/recipes/LowerQuantizeLinearExtendedRecipe.js";
import { LowerDequantizeLinearBlockedRecipe } from "./canonicalization/recipes/LowerDequantizeLinearBlockedRecipe.js";
import { LowerHardmaxDynamicRecipe } from "./canonicalization/recipes/LowerHardmaxDynamicRecipe.js";
import { LowerTriluDynamicRecipe } from "./canonicalization/recipes/LowerTriluDynamicRecipe.js";
import { LowerEyeLikeDynamicRecipe } from "./canonicalization/recipes/LowerEyeLikeDynamicRecipe.js";
import { LowerDetDynamicRecipe } from "./canonicalization/recipes/LowerDetDynamicRecipe.js";
import { LowerSwishRecipe } from "./canonicalization/recipes/LowerSwishRecipe.js";
import { LowerRMSNormalizationRecipe } from "./canonicalization/recipes/LowerRMSNormalizationRecipe.js";
import { LowerRotaryEmbeddingRecipe } from "./canonicalization/recipes/LowerRotaryEmbeddingRecipe.js";
import { LowerAttentionRecipe } from "./canonicalization/recipes/LowerAttentionRecipe.js";
import { LowerSpaceToDepthRecipe } from "./canonicalization/recipes/LowerSpaceToDepthRecipe.js";
import { LowerTensorScatterRecipe } from "./canonicalization/recipes/LowerTensorScatterRecipe.js";
import {
    LowerReductionNoopRecipe,
    REDUCTION_NOOP_OP_TYPES,
} from "./canonicalization/recipes/LowerReductionNoopRecipe.js";
import type { DecompositionRecipe } from "./Recipe.js";
import type { LoopLoweringRecipe } from "./loop-lowering/LoopLoweringRecipe.js";

// Export classes for manual instantiation
export {
    // Canonicalization Recipes
    LowerSoftmaxRecipe,
    LowerGemmRecipe,
    LowerSliceRecipe,
    LowerReluRecipe,
    LowerSubRecipe,
    LowerPadRecipe,
    LowerExpandRecipe,
    LowerConcatRecipe,
    LowerClipRecipe,
    LowerAveragePoolRecipe,
    LowerQuantizeLinearRecipe,
    LowerDequantizeLinearRecipe,
    LowerGroupNormalizationRecipe,
    LowerBatchNormalizationRecipe,
    LowerLayerNormalizationRecipe,
    LowerInstanceNormalizationRecipe,
    LowerAbsRecipe,
    LowerSignRecipe,
    LowerDivRecipe,
    LowerDivByConstantRecipe,
    LowerModRecipe,
    LowerPowRecipe,
    LowerPowSmallIntRecipe,
    LowerConv1x1ToMatMulRecipe,
    LowerNotRecipe,
    LowerSigmoidRecipe,
    LowerSoftsignRecipe,
    LowerTanRecipe,
    LowerSinhRecipe,
    LowerCoshRecipe,
    LowerTanhSigmoidRecipe,
    LowerTanhDivRecipe,
    LowerAsinhRecipe,
    LowerAcoshRecipe,
    LowerAtanhRecipe,
    LowerCeilRecipe,
    LowerRoundAddRecipe,
    LowerRoundStepRecipe,
    LowerIsNanRecipe,
    LowerIsInfRecipe,
    LowerSqrtRecipe,
    LowerLogRecipe,
    LowerSinRecipe,
    LowerCosRecipe,
    LowerAsinRecipe,
    LowerAcosRecipe,
    LowerAtanRecipe,
    LowerErfRecipe,
    LowerLeakyReluRecipe,
    LowerHardSigmoidRecipe,
    LowerSoftplusRecipe,
    LowerMishRecipe,
    LowerEluRecipe,
    LowerCeluRecipe,
    LowerSeluRecipe,
    LowerOrRecipe,
    LowerGreaterOrEqualRecipe,
    LowerLessRecipe,
    LowerLessOrEqualRecipe,
    LowerMinRecipe,
    LowerMaxRecipe,
    LowerFloorRecipe,
    LowerNegRecipe,
    LowerReciprocalRecipe,
    LowerExpRecipe,
    LowerCosPCRecipe,
    LowerSinPCRecipe,
    LowerLogPCRecipe,
    LowerSqrtPCRecipe,
    LowerCastLikeRecipe,
    LowerMeanRecipe,
    LowerSumRecipe,
    LowerBinarizerRecipe,
    LowerDynamicQuantizeLinearRecipe,
    LowerGeluRecipe,
    LowerHardSwishRecipe,
    LowerPReluRecipe,
    LowerShrinkRecipe,
    LowerThresholdedReluRecipe,
    LowerConvIntegerRecipe,
    LowerEyeLikeRecipe,
    LowerFlattenRecipe,
    LowerGlobalAveragePoolRecipe,
    LowerGlobalLpPoolRecipe,
    LowerGlobalMaxPoolRecipe,
    LowerHardmaxRecipe,
    LowerLogSoftmaxRecipe,
    LowerLpNormalizationRecipe,
    LowerMatMulIntegerRecipe,
    LowerOneHotRecipe,
    LowerQLinearAddRecipe,
    LowerQLinearConvRecipe,
    LowerQLinearMatMulRecipe,
    LowerSplitRecipe,
    LowerTileRecipe,
    LowerTriluRecipe,
    LowerLpPoolRecipe,
    LowerNegativeLogLikelihoodLossRecipe,
    LowerSoftmaxCrossEntropyLossRecipe,
    LowerGRURecipe,
    LowerLSTMRecipe,
    LowerRNNRecipe,
    LowerScanRecipe,
    LowerScatterRecipe,
    LowerArgMaxRecipe,
    LowerArgMinRecipe,
    LowerTopKRecipe,
    LowerEinsumRecipe,
    LowerDetRecipe,
    LowerRNNLoopRecipe,
    LowerGRULoopRecipe,
    LowerLSTMLoopRecipe,
    LowerSplitDynamicRecipe,
    LowerVariadicMinRecipe,
    LowerVariadicMaxRecipe,
    LowerArgMaxLoopRecipe,
    LowerArgMinLoopRecipe,
    LowerTopKLoopRecipe,
    LowerMaxPoolWithIndicesRecipe,
    LowerLpNormalizationGeneralRecipe,
    LowerQuantizeLinearExtendedRecipe,
    LowerDequantizeLinearBlockedRecipe,
    LowerHardmaxDynamicRecipe,
    LowerTriluDynamicRecipe,
    LowerEyeLikeDynamicRecipe,
    LowerDetDynamicRecipe,
    LowerSwishRecipe,
    LowerRMSNormalizationRecipe,
    LowerRotaryEmbeddingRecipe,
    LowerAttentionRecipe,
    LowerSpaceToDepthRecipe,
    LowerTensorScatterRecipe,
    LowerReductionNoopRecipe,

    // Loop Lowering Recipes
    LowerMatMulRecipe,
    LowerCoalescedMatMulRecipe,
    LowerConvRecipe,
    LowerElementWiseRecipe,
    LowerRangeRecipe,
    LowerReductionRecipe,
    LowerTransposeRecipe,
    LowerConvTransposeRecipe,
    LowerCumSumRecipe,
    LowerGatherElementsRecipe,
    LowerGatherNDRecipe,
    LowerScatterNDRecipe,
    LowerMaxPoolRecipe,
    LowerResizeRecipe,
    LowerReverseSequenceRecipe,
    LowerConvNDRecipe,
    LowerAveragePoolLoopRecipe,
    LowerSliceLoopRecipe,
    LowerPadLoopRecipe,
    LowerTileLoopRecipe,
    LowerOneHotLoopRecipe,
    LowerDynamicReductionRecipe,
    LowerResizeCubicRecipe,
    LowerDynamicBatchedMatMulRecipe,
    LowerConcatLoopRecipe,
    LowerSoftmaxLoopRecipe,
    LowerLayerNormLoopRecipe,
    LowerLogSoftmaxLoopRecipe,
    LowerRMSNormLoopRecipe,
    LowerDetLoopRecipe,
    LowerTopKScalarLoopRecipe,
    LowerDivByExactPowerOfTwoRecipe,
};

// Export an organized catalog object for easy IDE discovery/autocomplete
export const Recipes = {
    canonicalization: {
        Softmax: LowerSoftmaxRecipe,
        Gemm: LowerGemmRecipe,
        Slice: LowerSliceRecipe,
        Relu: LowerReluRecipe,
        Sub: LowerSubRecipe,
        Pad: LowerPadRecipe,
        Expand: LowerExpandRecipe,
        Concat: LowerConcatRecipe,
        Clip: LowerClipRecipe,
        AveragePool: LowerAveragePoolRecipe,
        QuantizeLinear: LowerQuantizeLinearRecipe,
        DequantizeLinear: LowerDequantizeLinearRecipe,
        GroupNormalization: LowerGroupNormalizationRecipe,
        BatchNormalization: LowerBatchNormalizationRecipe,
        LayerNormalization: LowerLayerNormalizationRecipe,
        InstanceNormalization: LowerInstanceNormalizationRecipe,
        Abs: LowerAbsRecipe,
        Sign: LowerSignRecipe,
        Div: LowerDivRecipe,
        DivByConstant: LowerDivByConstantRecipe,
        DivByExactPowerOfTwo: LowerDivByExactPowerOfTwoRecipe,
        Mod: LowerModRecipe,
        Pow: LowerPowRecipe,
        PowSmallInt: LowerPowSmallIntRecipe,
        Conv1x1ToMatMul: LowerConv1x1ToMatMulRecipe,
        Not: LowerNotRecipe,
        Sigmoid: LowerSigmoidRecipe,
        Softsign: LowerSoftsignRecipe,
        Tan: LowerTanRecipe,
        Sinh: LowerSinhRecipe,
        Cosh: LowerCoshRecipe,
        TanhSigmoid: LowerTanhSigmoidRecipe,
        TanhDiv: LowerTanhDivRecipe,
        Asinh: LowerAsinhRecipe,
        Acosh: LowerAcoshRecipe,
        Atanh: LowerAtanhRecipe,
        Ceil: LowerCeilRecipe,
        RoundAdd: LowerRoundAddRecipe,
        RoundStep: LowerRoundStepRecipe,
        IsNan: LowerIsNanRecipe,
        IsInf: LowerIsInfRecipe,
        Sqrt: LowerSqrtRecipe,
        Log: LowerLogRecipe,
        Sin: LowerSinRecipe,
        Cos: LowerCosRecipe,
        Asin: LowerAsinRecipe,
        Acos: LowerAcosRecipe,
        Atan: LowerAtanRecipe,
        Erf: LowerErfRecipe,
        LeakyRelu: LowerLeakyReluRecipe,
        HardSigmoid: LowerHardSigmoidRecipe,
        Softplus: LowerSoftplusRecipe,
        Mish: LowerMishRecipe,
        Elu: LowerEluRecipe,
        Celu: LowerCeluRecipe,
        Selu: LowerSeluRecipe,
        Or: LowerOrRecipe,
        GreaterOrEqual: LowerGreaterOrEqualRecipe,
        Less: LowerLessRecipe,
        LessOrEqual: LowerLessOrEqualRecipe,
        Min: LowerMinRecipe,
        Max: LowerMaxRecipe,
        Exp: LowerExpRecipe,
        Floor: LowerFloorRecipe,
        Reciprocal: LowerReciprocalRecipe,
        Neg: LowerNegRecipe,
        SinPC: LowerSinPCRecipe,
        CosPC: LowerCosPCRecipe,
        LogPC: LowerLogPCRecipe,
        SqrtPC: LowerSqrtPCRecipe,
        CastLike: LowerCastLikeRecipe,
        Mean: LowerMeanRecipe,
        Sum: LowerSumRecipe,
        Binarizer: LowerBinarizerRecipe,
        DynamicQuantizeLinear: LowerDynamicQuantizeLinearRecipe,
        Gelu: LowerGeluRecipe,
        HardSwish: LowerHardSwishRecipe,
        PRelu: LowerPReluRecipe,
        Shrink: LowerShrinkRecipe,
        ThresholdedRelu: LowerThresholdedReluRecipe,
        ConvInteger: LowerConvIntegerRecipe,
        EyeLike: LowerEyeLikeRecipe,
        Flatten: LowerFlattenRecipe,
        GlobalAveragePool: LowerGlobalAveragePoolRecipe,
        GlobalLpPool: LowerGlobalLpPoolRecipe,
        GlobalMaxPool: LowerGlobalMaxPoolRecipe,
        Hardmax: LowerHardmaxRecipe,
        LogSoftmax: LowerLogSoftmaxRecipe,
        LpNormalization: LowerLpNormalizationRecipe,
        MatMulInteger: LowerMatMulIntegerRecipe,
        OneHot: LowerOneHotRecipe,
        QLinearAdd: LowerQLinearAddRecipe,
        QLinearConv: LowerQLinearConvRecipe,
        QLinearMatMul: LowerQLinearMatMulRecipe,
        Split: LowerSplitRecipe,
        Tile: LowerTileRecipe,
        Trilu: LowerTriluRecipe,
        LpPool: LowerLpPoolRecipe,
        NegativeLogLikelihoodLoss: LowerNegativeLogLikelihoodLossRecipe,
        SoftmaxCrossEntropyLoss: LowerSoftmaxCrossEntropyLossRecipe,
        GRU: LowerGRURecipe,
        LSTM: LowerLSTMRecipe,
        RNN: LowerRNNRecipe,
        Scan: LowerScanRecipe,
        Scatter: LowerScatterRecipe,
        ArgMax: LowerArgMaxRecipe,
        ArgMin: LowerArgMinRecipe,
        TopK: LowerTopKRecipe,
        Einsum: LowerEinsumRecipe,
        Det: LowerDetRecipe,
        RNNLoop: LowerRNNLoopRecipe,
        GRULoop: LowerGRULoopRecipe,
        LSTMLoop: LowerLSTMLoopRecipe,
        SplitDynamic: LowerSplitDynamicRecipe,
        VariadicMin: LowerVariadicMinRecipe,
        VariadicMax: LowerVariadicMaxRecipe,
        ArgMaxLoop: LowerArgMaxLoopRecipe,
        ArgMinLoop: LowerArgMinLoopRecipe,
        TopKLoop: LowerTopKLoopRecipe,
        MaxPoolWithIndices: LowerMaxPoolWithIndicesRecipe,
        LpNormalizationGeneral: LowerLpNormalizationGeneralRecipe,
        QuantizeLinearExtended: LowerQuantizeLinearExtendedRecipe,
        DequantizeLinearBlocked: LowerDequantizeLinearBlockedRecipe,
        HardmaxDynamic: LowerHardmaxDynamicRecipe,
        TriluDynamic: LowerTriluDynamicRecipe,
        EyeLikeDynamic: LowerEyeLikeDynamicRecipe,
        DetDynamic: LowerDetDynamicRecipe,
        Swish: LowerSwishRecipe,
        RMSNormalization: LowerRMSNormalizationRecipe,
        RotaryEmbedding: LowerRotaryEmbeddingRecipe,
        Attention: LowerAttentionRecipe,
        SpaceToDepth: LowerSpaceToDepthRecipe,
        TensorScatter: LowerTensorScatterRecipe,
        ReductionNoop: LowerReductionNoopRecipe,
    },
    loopLowering: {
        MatMul: LowerMatMulRecipe,
        CoalescedMatMul: LowerCoalescedMatMulRecipe,
        Conv: LowerConvRecipe,
        ElementWise: LowerElementWiseRecipe,
        Range: LowerRangeRecipe,
        Reduction: LowerReductionRecipe,
        Transpose: LowerTransposeRecipe,
        ConvTranspose: LowerConvTransposeRecipe,
        CumSum: LowerCumSumRecipe,
        GatherElements: LowerGatherElementsRecipe,
        GatherND: LowerGatherNDRecipe,
        ScatterND: LowerScatterNDRecipe,
        MaxPool: LowerMaxPoolRecipe,
        Resize: LowerResizeRecipe,
        ReverseSequence: LowerReverseSequenceRecipe,
        ConvND: LowerConvNDRecipe,
        AveragePoolLoop: LowerAveragePoolLoopRecipe,
        SliceLoop: LowerSliceLoopRecipe,
        PadLoop: LowerPadLoopRecipe,
        TileLoop: LowerTileLoopRecipe,
        OneHotLoop: LowerOneHotLoopRecipe,
        DynamicReduction: LowerDynamicReductionRecipe,
        ResizeCubic: LowerResizeCubicRecipe,
        DynamicBatchedMatMul: LowerDynamicBatchedMatMulRecipe,
        ConcatLoop: LowerConcatLoopRecipe,
        SoftmaxLoop: LowerSoftmaxLoopRecipe,
        LayerNormLoop: LowerLayerNormLoopRecipe,
        LogSoftmaxLoop: LowerLogSoftmaxLoopRecipe,
        RMSNormLoop: LowerRMSNormLoopRecipe,
        DetLoop: LowerDetLoopRecipe,
        TopKScalarLoop: LowerTopKScalarLoopRecipe,
    },
};

/**
 * Instantiates the default ordered set of canonicalization recipes used by
 * `CanonicalizationPass` and interactive explorer sessions.
 */
export function createDefaultCanonicalizationRecipes(): DecompositionRecipe[] {
    return [
        new LowerSoftmaxRecipe(),
        new LowerSliceRecipe(),
        new LowerGemmRecipe(),
        new LowerQuantizeLinearRecipe(),
        new LowerDequantizeLinearRecipe(),
        new LowerPadRecipe(),
        new LowerExpandRecipe(),
        new LowerConcatRecipe(),
        new LowerClipRecipe(),
        new LowerAveragePoolRecipe(),
        new LowerConv1x1ToMatMulRecipe(),
        new LowerRNNLoopRecipe(),
        new LowerGRULoopRecipe(),
        new LowerLSTMLoopRecipe(),
        new LowerSplitDynamicRecipe(),
        new LowerVariadicMinRecipe(),
        new LowerVariadicMaxRecipe(),
        new LowerArgMaxLoopRecipe(),
        new LowerArgMinLoopRecipe(),
        new LowerTopKLoopRecipe(),
        new LowerMaxPoolWithIndicesRecipe(),
        new LowerLpNormalizationGeneralRecipe(),
        new LowerQuantizeLinearExtendedRecipe(),
        new LowerDequantizeLinearBlockedRecipe(),
        new LowerHardmaxDynamicRecipe(),
        new LowerTriluDynamicRecipe(),
        new LowerEyeLikeDynamicRecipe(),
        new LowerDetDynamicRecipe(),

        // ElementWise Operations
        new LowerReluRecipe(),
        new LowerSubRecipe(),
        new LowerGreaterOrEqualRecipe(),
        new LowerLessRecipe(),
        new LowerLessOrEqualRecipe(),
        new LowerMinRecipe(),
        new LowerMaxRecipe(),
        new LowerAbsRecipe(),
        new LowerSignRecipe(),
        new LowerLeakyReluRecipe(),
        new LowerHardSigmoidRecipe(),
        new LowerSoftplusRecipe(),
        new LowerMishRecipe(),
        new LowerEluRecipe(),
        new LowerCeluRecipe(),
        new LowerSeluRecipe(),
        new LowerOrRecipe(),
        new LowerDivByConstantRecipe(),
        new LowerDivRecipe(),
        new LowerModRecipe(),
        new LowerPowSmallIntRecipe(),
        new LowerPowRecipe(),
        new LowerNotRecipe(),
        new LowerSigmoidRecipe(),
        new LowerSoftsignRecipe(),
        new LowerTanRecipe(),
        new LowerSinhRecipe(),
        new LowerCoshRecipe(),
        new LowerTanhSigmoidRecipe(),
        new LowerTanhDivRecipe(),
        new LowerAsinhRecipe(),
        new LowerAcoshRecipe(),
        new LowerAtanhRecipe(),
        new LowerCeilRecipe(),
        new LowerRoundAddRecipe(),
        new LowerIsNanRecipe(),
        new LowerIsInfRecipe(),
        new LowerSqrtPCRecipe(),
        new LowerSqrtRecipe(),
        new LowerLogPCRecipe(),
        new LowerSinPCRecipe(),
        new LowerCosPCRecipe(),
        new LowerAsinRecipe(),
        new LowerAcosRecipe(),
        new LowerAtanRecipe(),
        new LowerErfRecipe(),
        new LowerExpRecipe(),
        new LowerFloorRecipe(),
        new LowerNegRecipe(),
        new LowerReciprocalRecipe(),
        new LowerCastLikeRecipe(),
        new LowerMeanRecipe(),
        new LowerSumRecipe(),
        new LowerBinarizerRecipe(),
        new LowerDynamicQuantizeLinearRecipe(),
        new LowerGeluRecipe(),
        new LowerHardSwishRecipe(),
        new LowerPReluRecipe(),
        new LowerShrinkRecipe(),
        new LowerThresholdedReluRecipe(),
        new LowerConvIntegerRecipe(),
        new LowerEyeLikeRecipe(),
        new LowerFlattenRecipe(),
        new LowerGlobalAveragePoolRecipe(),
        new LowerGlobalLpPoolRecipe(),
        new LowerGlobalMaxPoolRecipe(),
        new LowerHardmaxRecipe(),
        new LowerLogSoftmaxRecipe(),
        new LowerLpNormalizationRecipe(),
        new LowerMatMulIntegerRecipe(),
        new LowerOneHotRecipe(),
        new LowerQLinearAddRecipe(),
        new LowerQLinearConvRecipe(),
        new LowerQLinearMatMulRecipe(),
        new LowerSplitRecipe(),
        new LowerTileRecipe(),
        new LowerTriluRecipe(),
        new LowerLpPoolRecipe(),
        new LowerNegativeLogLikelihoodLossRecipe(),
        new LowerSoftmaxCrossEntropyLossRecipe(),
        new LowerGRURecipe(),
        new LowerLSTMRecipe(),
        new LowerRNNRecipe(),
        new LowerScanRecipe(),
        new LowerScatterRecipe(),
        new LowerArgMaxRecipe(),
        new LowerArgMinRecipe(),
        new LowerTopKRecipe(),
        new LowerEinsumRecipe(),
        new LowerDetRecipe(),

        // Exact Constant Strength Reduction (higher priority than approx DivByConstant)
        new LowerDivByExactPowerOfTwoRecipe(),

        // Normalization Operations
        new LowerBatchNormalizationRecipe(),
        new LowerLayerNormalizationRecipe(),
        new LowerInstanceNormalizationRecipe(),
        new LowerGroupNormalizationRecipe(),
        new LowerRMSNormalizationRecipe(),

        // Modern Activation, Sequence, Spatial & KV-Cache Operations (Opset 21..28)
        new LowerSwishRecipe(),
        new LowerRotaryEmbeddingRecipe(),
        new LowerAttentionRecipe(),
        new LowerSpaceToDepthRecipe(),
        new LowerTensorScatterRecipe(),
        ...REDUCTION_NOOP_OP_TYPES.map((opType) => new LowerReductionNoopRecipe(opType)),
    ];
}

/**
 * ONNX op types handled by Phase 2 `LoopLoweringPass` (beyond generic elementwise ops).
 * Used by `CanonicalizationPass` when computing ISA reachability under `TargetProfile`.
 */
export const LOOP_LOWERABLE_OP_TYPES: ReadonlySet<string> = new Set([
    "MatMul",
    "Conv",
    "ConvTranspose",
    "Transpose",
    "Range",
    "CumSum",
    "GatherElements",
    "GatherND",
    "ScatterND",
    "MaxPool",
    "AveragePool",
    "Resize",
    "ReverseSequence",
    "Slice",
    "Pad",
    "Tile",
    "OneHot",
    "Concat",
    "Softmax",
    "LayerNormalization",
    "LogSoftmax",
    "RMSNormalization",
    "Det",
    "TopK",
    "ReduceSum",
    "ReduceMean",
    "ReduceMax",
    "ReduceMin",
    "ReduceProd",
    "ReduceL1",
    "ReduceL2",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "ReduceSumSquare",
]);

/**
 * Instantiates the default set of loop-lowering recipes used by `LoopFusionMatcher`.
 */
export function createDefaultLoopLoweringRecipes(coalesce: boolean = true): LoopLoweringRecipe[] {
    return [
        new LowerElementWiseRecipe(),
        new LowerReductionRecipe(),
        new LowerTransposeRecipe(),
        new LowerRangeRecipe(),
        coalesce ? new LowerCoalescedMatMulRecipe() : new LowerMatMulRecipe(),
        new LowerConvRecipe(),
        new LowerConvNDRecipe(),
        new LowerAveragePoolLoopRecipe(),
        new LowerCumSumRecipe(),
        new LowerReverseSequenceRecipe(),
        new LowerGatherElementsRecipe(),
        new LowerGatherNDRecipe(),
        new LowerMaxPoolRecipe(),
        new LowerScatterNDRecipe(),
        new LowerConvTransposeRecipe(),
        new LowerResizeRecipe(),
        new LowerSliceLoopRecipe(),
        new LowerPadLoopRecipe(),
        new LowerTileLoopRecipe(),
        new LowerOneHotLoopRecipe(),
        new LowerDynamicReductionRecipe(),
        new LowerResizeCubicRecipe(),
        new LowerDynamicBatchedMatMulRecipe(),
        new LowerConcatLoopRecipe(),
        new LowerSoftmaxLoopRecipe(),
        new LowerLayerNormLoopRecipe(),
        new LowerLogSoftmaxLoopRecipe(),
        new LowerRMSNormLoopRecipe(),
        new LowerDetLoopRecipe(),
        new LowerTopKScalarLoopRecipe(),
    ];
}

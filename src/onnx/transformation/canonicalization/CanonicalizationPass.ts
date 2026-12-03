import type OnnxGraph from "../../ir/OnnxGraph.js";
import OperationNode from "../../ir/OperationNode.js";
import TensorNode from "../../ir/TensorNode.js";
import { getSubgraphMeta } from "../../ir/GraphBuilder.js";
import type { GraphPass } from "../PassManager.js";
import { DataType, type ValueNode } from "../../ir/OnnxTypes.js";
import { TrackedGraphBuilder } from "../tracking/TrackedGraphBuilder.js";
import { AddNodeAction } from "../tracking/GraphActions.js";
import type { HistoryManager } from "../tracking/HistoryManager.js";
import { TransformationOpportunity } from "../TransformationOpportunity.js";
import type { DecompositionRecipe } from "../Recipe.js";
import {
    assignRegionScopeTag,
    getIntsAttr,
    getRegionScopeTag,
    topologicalSortOperationNodes,
    toStaticShape,
} from "../../utils/index.js";
import {
    LOOP_LOWERING_RECIPE_NAMES,
    lookupScheduleMap,
    type ScheduleConfig,
} from "../schedule/Schedule.js";
import { createDefaultCanonicalizationRecipes, LOOP_LOWERABLE_OP_TYPES } from "../RecipeCatalog.js";
import { isRecipeAllowed, type RecipeFilterOptions } from "../../../DecompositionOptions.js";
import {
    computeTargetLoweringDepths,
    isOpNativeForCanonicalization,
    selectBestRecipeForTarget,
    type RecipeSelectionStrategy,
    type TargetProfile,
} from "../TargetProfile.js";

/**
 * Normalization pass that rewrites high-level ONNX operations into simpler
 * primitive subgraphs using priority-ordered `DecompositionRecipe` instances.
 *
 * Supports optional recursion into control-flow regions (`recurse`), deferral of
 * ops with dedicated loop-lowering recipes (`loopLowering`), and 0D scalar-only
 * post-loop lowering (`scalar0DOnly`).
 */
export class CanonicalizationPass implements GraphPass {
    public readonly name = "Canonicalization";

    /** Maps ONNX opTypes to priority-sorted candidate recipes (first match wins). */
    private registry = new Map<string, DecompositionRecipe[]>();

    /** Cached target-ISA lowering depths keyed by primary dtype (invalidated on `register`). */
    private targetDepthCache = new Map<DataType | undefined, Map<string, number>>();

    constructor(
        private customRecipes?: DecompositionRecipe[],
        private options: {
            loopLowering?: boolean;
            recurse?: boolean;
            regionOnly?: boolean;
            scalar0DOnly?: boolean;
            schedule?: ScheduleConfig;
            /** Operations natively supported by the target hardware (skipped unless schedule overrides). */
            nativePrimitives?: ReadonlySet<string>;
            /** Full target profile (enables dtype-aware `nativeOpDataTypes` and custom `isNativeOp`). */
            targetProfile?: TargetProfile;
            /** Optional recipe policy filter (`exactOnly`, `allowedRecipes`, `disabledRecipes`, `predicate`). */
            recipeFilter?: RecipeFilterOptions;
            /** Optional recipe selection strategy override (`"isa-guided"` by default when `targetProfile` is set). */
            recipeSelection?: RecipeSelectionStrategy;
        } = {},
    ) {
        const recipes = customRecipes ?? createDefaultCanonicalizationRecipes();
        for (const recipe of recipes) {
            this.register(recipe);
        }
    }

    /** Registers a recipe under its `targetOp`, maintaining descending priority order. */
    public register(recipe: DecompositionRecipe): void {
        this.targetDepthCache.clear();
        const key = String(recipe.targetOp);
        const existing = this.registry.get(key);
        if (existing !== undefined) {
            existing.push(recipe);
            existing.sort((a, b) => b.priority - a.priority);
        } else {
            this.registry.set(key, [recipe]);
        }
    }

    /** Returns all registered canonicalization recipes for `opType` in priority order. */
    public getRecipesFor(opType: string): readonly DecompositionRecipe[] {
        return this.registry.get(opType) ?? [];
    }

    /** Lazily computes and caches minimum lowering depths toward `options.targetProfile`. */
    private getTargetLoweringDepths(primaryDtype?: DataType): Map<string, number> | undefined {
        const profile = this.options.targetProfile;
        if (profile === undefined || profile.nativePrimitives.size === 0) {
            return undefined;
        }
        const cacheKey = profile.nativeOpDataTypes !== undefined ? primaryDtype : undefined;
        let cached = this.targetDepthCache.get(cacheKey);
        if (cached !== undefined) return cached;

        const filter = this.options.recipeFilter;
        const allowedSet =
            filter?.allowedRecipes !== undefined ? new Set(filter.allowedRecipes) : undefined;
        const disabledSet =
            filter?.disabledRecipes !== undefined ? new Set(filter.disabledRecipes) : undefined;
        const staticRecipeFilter =
            filter !== undefined
                ? (r: { readonly name: string; readonly precision: string }): boolean => {
                      if (filter.exactOnly === true && r.precision === "approximation") {
                          return false;
                      }
                      if (allowedSet !== undefined && !allowedSet.has(r.name)) return false;
                      if (disabledSet !== undefined && disabledSet.has(r.name)) return false;
                      return true;
                  }
                : undefined;

        cached = computeTargetLoweringDepths(profile, this.registry, {
            ...(this.options.loopLowering === true
                ? { phase2LowerableOps: LOOP_LOWERABLE_OP_TYPES }
                : {}),
            ...(cacheKey !== undefined ? { primaryDtype: cacheKey } : {}),
            ...(staticRecipeFilter !== undefined ? { recipeFilter: staticRecipeFilter } : {}),
        });
        this.targetDepthCache.set(cacheKey, cached);
        return cached;
    }

    /**
     * Checks whether `op` should bypass algebraic canonicalization so that Phase 2
     * loop-lowering can emit a more compact fused or scalar Loop directly.
     */
    private shouldDeferToLoopLowering(op: OperationNode.Class): boolean {
        if (this.options.loopLowering !== true) return false;
        const ins = op.getInputs();
        if (!ins || ins.length === 0) return false;

        if (op.type === "Slice") {
            const rank = ins[0].shape.length;
            const k = ins.length > 1 ? toStaticShape(ins[1].shape)[0] : -1;
            return rank > 0 && k > 1;
        }

        if (op.type === "Concat") {
            if (ins.length < 2 || ins.length > 8) return false;
            const rank = ins[0].shape.length;
            if (rank <= 0) return false;
            const isSmallIntShape =
                rank === 1 &&
                (ins[0].literalType === DataType.INT64 || ins[0].literalType === DataType.INT32);
            return (
                !isSmallIntShape &&
                ins.every((t: ValueNode) => Array.isArray(t.shape) && t.shape.length === rank)
            );
        }

        if (op.type === "AveragePool") {
            const rank = ins[0].shape.length;
            if (rank < 3) return false;
            const kernel = getIntsAttr(op, "kernel_shape", []);
            return kernel.length === rank - 2;
        }

        if (op.type === "Det") {
            const dims = toStaticShape(ins[0].shape);
            if (dims.length < 2) return false;
            const n = dims[dims.length - 1];
            const m = dims[dims.length - 2];
            if ((n !== -1 && n < 1) || (m !== -1 && m < 1)) return false;
            if (n !== -1 && m !== -1 && n !== m) return false;
            // Keep algebraic closed-form LowerDet for static 1x1..3x3; defer N >= 4 or dynamic dims to LowerDetLoop.
            return n === -1 || m === -1 || n >= 4 || dims.slice(0, -2).includes(-1);
        }

        if (op.type === "TopK") {
            return (
                ins.length >= 2 &&
                Array.isArray(ins[0].shape) &&
                ins[0].shape.length >= 1 &&
                op.getOutputs().length >= 2
            );
        }

        return false;
    }

    public run(graph: OnnxGraph.Class, historyManager: HistoryManager): boolean {
        return this.runImpl(graph, historyManager, this.options.regionOnly === true);
    }

    private runImpl(
        graph: OnnxGraph.Class,
        historyManager: HistoryManager,
        regionOnly: boolean,
    ): boolean {
        let globalChanged = false;

        if (this.options.recurse === true) {
            const meta = getSubgraphMeta(graph);
            if (meta.hasNestedRegions) {
                for (const op of [...meta.regionOps]) {
                    if (!graph.hasNode(op.id)) continue;
                    for (const region of op.regions) {
                        assignRegionScopeTag(region, "canon");
                        if (this.runImpl(region, historyManager, false)) {
                            globalChanged = true;
                        }
                    }
                }
            }
        }

        if (regionOnly) {
            return globalChanged;
        }

        const isScalar0DOp = (op: OperationNode.Class): boolean => {
            const ins = op.getInputs() ?? [];
            const outs = op.getOutgoers.targets.filterIs(TensorNode).toArray();
            if (outs.length === 0) return false;
            return (
                ins.every((v) => Array.isArray(v.shape) && v.shape.length === 0) &&
                outs.every((v) => Array.isArray(v.shape) && v.shape.length === 0)
            );
        };

        let localChanged = true;

        while (localChanged) {
            localChanged = false;
            const ops = topologicalSortOperationNodes(graph);

            for (const op of ops) {
                if (!graph.hasNode(op.id)) continue;

                // Fast-path O(1) filter: skip ops with no registered canonicalization recipes
                // before invoking any Cytoscape outgoer/shape queries.
                const candidates = this.registry.get(op.type);
                if (candidates === undefined) continue;

                const stopPhase = lookupScheduleMap(this.options.schedule?.stopAt, op);
                if (stopPhase === "none") continue;

                const preferredRecipe = lookupScheduleMap(
                    this.options.schedule?.recipeOverrides,
                    op,
                );
                if (
                    preferredRecipe !== undefined &&
                    this.options.loopLowering !== undefined &&
                    LOOP_LOWERING_RECIPE_NAMES.has(preferredRecipe)
                ) {
                    continue;
                }
                if (preferredRecipe === undefined) {
                    const isNative =
                        this.options.targetProfile !== undefined
                            ? isOpNativeForCanonicalization(this.options.targetProfile, op)
                            : this.options.nativePrimitives?.has(op.type) === true;
                    if (isNative) {
                        continue;
                    }
                }

                if (this.options.scalar0DOnly === true) {
                    // Preserve integer index Mod arithmetic inside Loop bodies
                    const dt = op.getInputs()?.[0]?.literalType as DataType | undefined;
                    if (
                        op.type === "Mod" &&
                        (dt === DataType.INT64 ||
                            dt === DataType.INT32 ||
                            dt === DataType.INT16 ||
                            dt === DataType.INT8 ||
                            dt === DataType.UINT64 ||
                            dt === DataType.UINT32 ||
                            dt === DataType.UINT16 ||
                            dt === DataType.UINT8)
                    ) {
                        continue;
                    }
                    if (!isScalar0DOp(op)) continue;
                }

                if (preferredRecipe === undefined && this.shouldDeferToLoopLowering(op)) continue;

                const recipeFilter = this.options.recipeFilter;
                const isEligible = (c: DecompositionRecipe): boolean =>
                    isRecipeAllowed(c, op, recipeFilter) && c.match(op);

                const effectiveStrategy =
                    this.options.recipeSelection ??
                    this.options.targetProfile?.recipeSelection ??
                    "isa-guided";

                let recipe: DecompositionRecipe | undefined;
                if (preferredRecipe !== undefined) {
                    recipe =
                        candidates.find((c) => c.name === preferredRecipe && isEligible(c)) ??
                        candidates.find((c) => isEligible(c));
                } else if (
                    this.options.targetProfile !== undefined &&
                    effectiveStrategy !== "priority" &&
                    candidates.length > 1
                ) {
                    const eligible = candidates.filter((candidate) => isEligible(candidate));
                    if (eligible.length > 1) {
                        const primaryDtype =
                            (op.getInputs()?.[0]?.literalType as DataType | undefined) ??
                            (op.getOutputs()[0]?.literalType as DataType | undefined);
                        const loweringDepthByOp = this.getTargetLoweringDepths(primaryDtype);
                        recipe = selectBestRecipeForTarget(
                            eligible,
                            op,
                            this.options.targetProfile,
                            "canonicalization",
                            {
                                ...(loweringDepthByOp !== undefined ? { loweringDepthByOp } : {}),
                                strategy: effectiveStrategy,
                            },
                        );
                    } else {
                        recipe = eligible[0];
                    }
                } else {
                    recipe = candidates.find((candidate) => isEligible(candidate));
                }
                if (recipe === undefined) continue;

                const opportunity = new TransformationOpportunity(
                    recipe.name,
                    op.id,
                    `Apply ${recipe.name} to ${op.type}`,
                    (builder) => recipe.apply(op, builder),
                );

                const prevOps = op.getMetadata("sourceOps");
                const prevTypes = op.getMetadata("sourceOpTypes");
                const inheritedSrcOps = Array.from(
                    new Set([...(Array.isArray(prevOps) ? prevOps.map(String) : []), op.id]),
                );
                const inheritedSrcTypes = Array.from(
                    new Set([...(Array.isArray(prevTypes) ? prevTypes.map(String) : []), op.type]),
                );
                const builder = new TrackedGraphBuilder(
                    graph,
                    opportunity.id,
                    opportunity.description,
                    getRegionScopeTag(graph, "canonicalization"),
                );

                opportunity.apply(builder);

                localChanged = true;
                globalChanged = true;

                const patch = builder.commitPatch({
                    passName: this.name,
                    recipeName: recipe.name,
                    sourceNodeIds: [op.id],
                    sourceOpTypes: [op.type],
                });
                for (const action of patch.actions) {
                    if (
                        action instanceof AddNodeAction &&
                        action.snapshot.kind === "OperationNode"
                    ) {
                        const addedNode = graph.getNodeById(action.snapshot.id);
                        if (addedNode !== undefined && addedNode.is(OperationNode)) {
                            const newOp = addedNode.as(OperationNode);
                            newOp.setMetadata("sourceOps", inheritedSrcOps);
                            newOp.setMetadata("sourceOpTypes", inheritedSrcTypes);
                        }
                    }
                }
                historyManager.pushPatch(patch);
            }
        }

        return globalChanged;
    }
}

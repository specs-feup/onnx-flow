import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import * as ort from "onnxruntime-web";
import { describe, it, expect, beforeAll } from "vitest";
import OnnxGraph from "../../../src/onnx/ir/OnnxGraph.js";
import TensorNode from "../../../src/onnx/ir/TensorNode.js";
import { DataType } from "../../../src/onnx/ir/OnnxTypes.js";
import { GraphBuilder } from "../../../src/onnx/ir/GraphBuilder.js";
import { initializeSchemaRegistry } from "../../../src/onnx/schema/index.js";
import OnnxGraphTransformer from "../../../src/onnx/transformation/index.js";
import {
    BUILTIN_TARGET_PROFILES,
    resolveTargetProfile,
    type TargetProfile,
} from "../../../src/onnx/transformation/TargetProfile.js";
import { resolveOptimizationOptions } from "../../../src/DecompositionOptions.js";
import type { GraphPass } from "../../../src/onnx/transformation/GraphPass.js";
import { makeTensorProto } from "../../../src/onnx/utils/index.js";
import {
    compareOrtOutputs,
    ensureProtoExists,
    exportGraphToOnnx,
} from "../../helpers/OrtHarness.js";

function collectAllOpTypes(graph: OnnxGraph.Class): Set<string> {
    const types = new Set<string>();
    for (const op of graph.getOperationNodes()) {
        types.add(op.type);
        for (const region of op.regions) {
            for (const t of collectAllOpTypes(region)) {
                types.add(t);
            }
        }
    }
    return types;
}

function buildSoftmaxGraph(): OnnxGraph.Class {
    const g = OnnxGraph.create();
    const b = new GraphBuilder(g, "sm");
    const x = b.createTensor("X", DataType.FLOAT, [2, 4], "input");
    const [y] = b.createOp("Softmax", [x], { axis: -1 }, [{ type: DataType.FLOAT, shape: [2, 4] }]);
    if (y.is(TensorNode)) y.as(TensorNode).setType("output");
    return g;
}

async function assertOrtEquivalence(
    original: OnnxGraph.Class,
    transformed: OnnxGraph.Class,
    feeds: Record<string, ort.Tensor>,
    tol: number = 1e-3,
): Promise<void> {
    ensureProtoExists();
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "onnx-flow-custom-"));
    try {
        const origPath = path.join(tmpDir, "orig.onnx");
        const transPath = path.join(tmpDir, "trans.onnx");
        await exportGraphToOnnx(original, origPath);
        await exportGraphToOnnx(transformed, transPath);

        const origSess = await ort.InferenceSession.create(origPath);
        const transSess = await ort.InferenceSession.create(transPath);
        const origOut = await origSess.run(feeds);
        const transOut = await transSess.run(feeds);

        const cmp = compareOrtOutputs(origOut, transOut, { tol });
        expect(cmp.passed, cmp.message).toBe(true);
    } finally {
        fs.rmSync(tmpDir, { recursive: true, force: true });
    }
}

describe("Customization Control: TargetProfile, OptimizationOptions, PassManager & Reports", () => {
    beforeAll(() => {
        initializeSchemaRegistry();
    });

    it("resolves built-in and custom TargetProfiles and rejects unknown profile names", () => {
        expect(resolveTargetProfile("scalar-cgra")).toBe(BUILTIN_TARGET_PROFILES["scalar-cgra"]);
        expect(resolveTargetProfile("vector-dsp")).toBe(BUILTIN_TARGET_PROFILES["vector-dsp"]);
        expect(resolveTargetProfile(undefined)).toBeUndefined();

        const custom: TargetProfile = {
            name: "custom-npu",
            description: "Custom NPU with native Softmax",
            nativePrimitives: new Set(["Softmax", "Add", "Mul"]),
        };
        expect(resolveTargetProfile(custom)).toBe(custom);

        expect(() => resolveTargetProfile("nonexistent" as "scalar-cgra")).toThrow(
            /Unknown target profile/,
        );
    });

    it("vector-dsp profile preserves native Exp/Div/ReduceMax/ReduceSum/Sub on Softmax and matches ORT", async () => {
        const original = buildSoftmaxGraph();
        const transformed = buildSoftmaxGraph();

        const report = new OnnxGraphTransformer({
            targetProfile: "vector-dsp",
        }).applyWithReport(transformed);

        expect(report.targetProfile?.name).toBe("vector-dsp");
        const emitted = collectAllOpTypes(transformed);

        // Native vector-dsp ops must be preserved (no scalar Exp/Div approximation explosion)
        expect(emitted.has("ReduceMax")).toBe(true);
        expect(emitted.has("ReduceSum")).toBe(true);
        expect(emitted.has("Exp")).toBe(true);
        expect(emitted.has("Div")).toBe(true);
        expect(emitted.has("Sub")).toBe(true);

        // Every emitted op must be native to vector-dsp
        for (const opType of emitted) {
            expect(BUILTIN_TARGET_PROFILES["vector-dsp"].nativePrimitives.has(opType)).toBe(true);
        }

        await assertOrtEquivalence(original, transformed, {
            sm_X: new ort.Tensor("float32", new Float32Array([1, 2, 3, 4, -1, 0, 1, 2]), [2, 4]),
        });
    });

    it("scalar-cgra profile preserves native Sub inside scalar Loops while lowering all non-native ops", async () => {
        const original = buildSoftmaxGraph();
        const transformed = buildSoftmaxGraph();

        const report = new OnnxGraphTransformer({
            targetProfile: "scalar-cgra",
        }).applyWithReport(transformed);

        expect(report.targetProfile?.name).toBe("scalar-cgra");
        const emitted = collectAllOpTypes(transformed);

        // Native scalar-cgra Sub should be preserved instead of rewritten to Add + Mul(-1)
        expect(emitted.has("Sub")).toBe(true);
        expect(emitted.has("Loop")).toBe(true);

        // Every emitted op must belong to scalar-cgra.nativePrimitives (zero leaks)
        for (const opType of emitted) {
            expect(BUILTIN_TARGET_PROFILES["scalar-cgra"].nativePrimitives.has(opType)).toBe(true);
        }

        await assertOrtEquivalence(original, transformed, {
            sm_X: new ort.Tensor("float32", new Float32Array([1, 2, 3, 4, -1, 0, 1, 2]), [2, 4]),
        });
    });

    it("supports granular OptimizationOptions toggles including opt-in history tracking", () => {
        const allOff = resolveOptimizationOptions(false);
        expect(allOff.convBnFolding).toBe(false);
        expect(allOff.constantFolding).toBe(false);
        expect(allOff.trackHistory).toBe(false);

        const partial = resolveOptimizationOptions({
            constantFolding: false,
            trackHistory: true,
        });
        expect(partial.convBnFolding).toBe(true);
        expect(partial.dce).toBe(true);
        expect(partial.constantFolding).toBe(false);
        expect(partial.trackHistory).toBe(true);

        const buildFoldableGraph = (prefix: string): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, prefix);
            const x = b.createTensor("X", DataType.FLOAT, [2], "input");
            const c1 = b.createConstant("c1", makeTensorProto(DataType.FLOAT, [2], [1, 2]));
            const c2 = b.createConstant("c2", makeTensorProto(DataType.FLOAT, [2], [3, 4]));
            const [sum] = b.createOp("Add", [c1, c2], {}, [{ type: DataType.FLOAT, shape: [2] }]);
            const [y] = b.createOp("Mul", [x, sum], {}, [{ type: DataType.FLOAT, shape: [2] }]);
            if (y.is(TensorNode)) y.as(TensorNode).setType("output");
            return g;
        };

        // Constant folding disabled via granular options preserves Add(const, const)
        const g1 = buildFoldableGraph("cf_off");
        new OnnxGraphTransformer({
            canonicalize: false,
            loopLowering: false,
            optimize: { constantFolding: false },
        }).apply(g1);
        expect(
            g1
                .getOperationNodes()
                .toArray()
                .some((o) => o.type === "Add"),
        ).toBe(true);

        // With constantFolding: true and trackHistory: true, Add is folded and recorded in history
        const g2 = buildFoldableGraph("cf_on");
        const report = new OnnxGraphTransformer({
            canonicalize: false,
            loopLowering: false,
            optimize: { constantFolding: true, trackHistory: true },
        }).applyWithReport(g2);

        expect(
            g2
                .getOperationNodes()
                .toArray()
                .some((o) => o.type === "Add"),
        ).toBe(false);
        expect(
            report.history.getHistory().some((p) => p.meta?.passName === "ConstantFolding"),
        ).toBe(true);
    });

    it("allows inspecting and customizing the PassManager via buildPassManager and editing helpers", () => {
        const transformer = new OnnxGraphTransformer({
            canonicalize: true,
            loopLowering: false,
            optimize: { convBnFolding: false, dce: true, constantFolding: true },
        });
        const pm = transformer.buildPassManager();
        const initialNames = pm.getPasses().map((p) => p.name);
        expect(initialNames).not.toContain("ConvBnFolding");
        expect(initialNames).toContain("Canonicalization");
        expect(initialNames).toContain("ConstantFolding");

        const executionOrder: string[] = [];
        const beforePass: GraphPass = {
            name: "CustomBeforeCanon",
            run: () => {
                executionOrder.push("CustomBeforeCanon");
                return false;
            },
        };
        const afterPass: GraphPass = {
            name: "CustomAfterCanon",
            run: () => {
                executionOrder.push("CustomAfterCanon");
                return false;
            },
        };
        const replacementPass: GraphPass = {
            name: "ReplacedCF",
            run: () => {
                executionOrder.push("ReplacedCF");
                return false;
            },
        };

        pm.insertPassBefore("Canonicalization", beforePass)
            .insertPassAfter("Canonicalization", afterPass)
            .replacePass("ConstantFolding", replacementPass)
            .removePass("CommonSubexpressionElimination");

        const updatedNames = pm.getPasses().map((p) => p.name);
        const canonIdx = updatedNames.indexOf("Canonicalization");
        expect(updatedNames[canonIdx - 1]).toBe("CustomBeforeCanon");
        expect(updatedNames[canonIdx + 1]).toBe("CustomAfterCanon");
        expect(updatedNames).toContain("ReplacedCF");
        expect(updatedNames).not.toContain("CommonSubexpressionElimination");

        const g = buildSoftmaxGraph();
        const runReport = pm.runWithReport(g);
        expect(executionOrder).toEqual(["CustomBeforeCanon", "CustomAfterCanon", "ReplacedCF"]);
        expect(runReport.passes.length).toBe(updatedNames.length);
        expect(runReport.totalDurationMs).toBeGreaterThanOrEqual(0);
        expect(runReport.passes.some((p) => p.name === "Canonicalization" && p.changed)).toBe(true);
    });
});

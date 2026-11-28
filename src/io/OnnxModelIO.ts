import fs from "fs";
import path from "path";
import type OnnxGraph from "../onnx/ir/OnnxGraph.js";
import type { RawOnnxModel } from "../onnx/ir/OnnxTypes.js";
import { initializeSchemaRegistry } from "../onnx/schema/index.js";
import { onnx2json } from "./OnnxToJson.js";
import { createGraph } from "./OnnxGraphLoader.js";
import { convertFlowGraphToOnnxJson, prepareGraphForExport } from "./OnnxGraphExporter.js";
import { encodeRawOnnxToBuffer } from "./JsonToOnnx.js";

/** Options controlling binary `.onnx` export from an in-memory `OnnxGraph`. */
export interface OnnxExportOptions {
    targetOpset?: number;
    irVersion?: number;
    graphName?: string;
}

/**
 * Loads a binary `.onnx` file or ONNX `.json` file directly into an `OnnxGraph`.
 */
export async function loadOnnxFile(
    inputPath: string,
    targetOpset?: number,
): Promise<OnnxGraph.Class> {
    initializeSchemaRegistry();
    const raw: RawOnnxModel = inputPath.endsWith(".json")
        ? (JSON.parse(fs.readFileSync(inputPath, "utf-8")) as RawOnnxModel)
        : await onnx2json(inputPath);
    const graph = createGraph(raw, targetOpset);
    if (targetOpset !== undefined) {
        graph.setTargetOpset(targetOpset, true);
    }
    return graph;
}

/**
 * Serializes an in-memory `OnnxGraph` directly into a binary `.onnx` protobuf buffer.
 */
export async function exportGraphToOnnxBuffer(
    graph: OnnxGraph.Class,
    options?: OnnxExportOptions,
): Promise<Uint8Array> {
    prepareGraphForExport(graph);
    const versionOpts =
        options?.targetOpset !== undefined || options?.irVersion !== undefined
            ? {
                  ...(options.targetOpset !== undefined
                      ? { targetOpset: options.targetOpset }
                      : {}),
                  ...(options.irVersion !== undefined ? { irVersion: options.irVersion } : {}),
              }
            : undefined;
    const rawJson = convertFlowGraphToOnnxJson(graph, options?.graphName, 0, versionOpts);
    return await encodeRawOnnxToBuffer(rawJson, versionOpts);
}

/**
 * Exports an in-memory `OnnxGraph` directly to a binary `.onnx` file on disk,
 * creating parent directories automatically if needed.
 */
export async function exportGraphToOnnx(
    graph: OnnxGraph.Class,
    outputPath: string,
    options?: OnnxExportOptions,
): Promise<void> {
    const buffer = await exportGraphToOnnxBuffer(graph, options);
    const dir = path.dirname(outputPath);
    if (dir !== "" && dir !== ".") {
        fs.mkdirSync(dir, { recursive: true });
    }
    fs.writeFileSync(outputPath, buffer);
}

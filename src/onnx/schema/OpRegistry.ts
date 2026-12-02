import type { OpSchema } from "./OpSchema.js";
import { StandardOps } from "./definitions/standard-ops/index.js";
import { LATEST_ONNX_OPSET } from "../utils/Constants.js";

export class OpRegistry {
    private static instance: OpRegistry | undefined;
    // Map<OpType, Map<Version, Schema>>
    private schemas: Map<string, Map<number, OpSchema>> = new Map();

    private constructor() {}

    public static getInstance(): OpRegistry {
        if (OpRegistry.instance === undefined) {
            OpRegistry.instance = new OpRegistry();

            // Auto-initialize standard schemas so the registry is never empty
            OpRegistry.instance.registerAll(StandardOps);
        }
        return OpRegistry.instance;
    }

    /**
     * Register a new operator schema.
     */
    public register(schema: OpSchema): void {
        if (!this.schemas.has(schema.opType)) {
            this.schemas.set(schema.opType, new Map());
        }
        this.schemas.get(schema.opType)!.set(schema.sinceVersion, schema);
    }

    /**
     * Register multiple schemas at once.
     */
    public registerAll(schemas: OpSchema[]): void {
        schemas.forEach((s) => this.register(s));
    }

    /**
     * Retrieve all registered versions of an operator sorted by sinceVersion ascending.
     */
    public getAllVersions(opType: string): OpSchema[] {
        const versionMap = this.schemas.get(opType);
        if (!versionMap) return [];
        return Array.from(versionMap.values()).sort((a, b) => a.sinceVersion - b.sinceVersion);
    }

    /**
     * Retrieve the lowest registered sinceVersion for an operator, if any.
     */
    public getMinSinceVersion(opType: string): number | undefined {
        const versions = this.getAllVersions(opType);
        return versions.length > 0 ? versions[0].sinceVersion : undefined;
    }

    /**
     * Retrieve the schema for a specific operator and opset version.
     */
    public get(opType: string, opsetVersion: number = LATEST_ONNX_OPSET): OpSchema | undefined {
        const versionMap = this.schemas.get(opType);
        if (!versionMap) return undefined;

        let bestVersion = -1;
        for (const v of versionMap.keys()) {
            if (v <= opsetVersion && v > bestVersion) {
                bestVersion = v;
            }
        }

        if (bestVersion === -1) return undefined;
        return versionMap.get(bestVersion);
    }

    /**
     * Returns the latest registered schema for every operator type in alphabetical order.
     */
    public getAllLatestSchemas(opsetVersion: number = LATEST_ONNX_OPSET): OpSchema[] {
        const result: OpSchema[] = [];
        for (const opType of Array.from(this.schemas.keys()).sort((a, b) => a.localeCompare(b))) {
            const schema = this.get(opType, opsetVersion);
            if (schema !== undefined) result.push(schema);
        }
        return result;
    }
}

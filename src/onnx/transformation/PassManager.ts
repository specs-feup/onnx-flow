import type OnnxGraph from "../ir/OnnxGraph.js";
import { HistoryManager } from "./tracking/HistoryManager.js";
import type { GraphPass } from "./GraphPass.js";

export type { GraphPass } from "./GraphPass.js";
export { BaseGraphPass } from "./GraphPass.js";

/** Telemetry recorded for a single pass execution inside `PassManager.runWithReport`. */
export interface PassExecutionEntry {
    readonly name: string;
    readonly iteration: number;
    readonly changed: boolean;
    readonly durationMs: number;
    readonly patchesAdded: number;
    readonly opCountBefore: number;
    readonly opCountAfter: number;
}

/** Structured report returned by `PassManager.runWithReport`. */
export interface PassManagerRunReport {
    readonly history: HistoryManager;
    readonly iterations: number;
    readonly converged: boolean;
    readonly totalDurationMs: number;
    readonly passes: readonly PassExecutionEntry[];
}

function countOpsRecursively(graph: OnnxGraph.Class): number {
    let total = 0;
    for (const op of graph.getOperationNodes()) {
        total++;
        for (const region of op.regions) {
            total += countOpsRecursively(region);
        }
    }
    return total;
}

/**
 * Composable `GraphPass` that runs a sub-pipeline of passes repeatedly until a
 * fixed point is reached (no pass reports a mutation) or `maxIterations` elapses.
 */
export class FixedPointPassGroup implements GraphPass {
    constructor(
        public readonly name: string,
        private readonly passes: readonly GraphPass[],
        private readonly maxIterations: number = 8,
    ) {}

    /** Returns the child passes belonging to this fixed-point group. */
    public getPasses(): readonly GraphPass[] {
        return this.passes;
    }

    public run(graph: OnnxGraph.Class, historyManager?: HistoryManager): boolean {
        let everChanged = false;
        for (let i = 0; i < this.maxIterations; i++) {
            let iterChanged = false;
            for (const pass of this.passes) {
                if (pass.run(graph, historyManager)) {
                    iterChanged = true;
                    everChanged = true;
                }
            }
            if (!iterChanged) {
                break;
            }
        }
        return everChanged;
    }
}

/**
 * Orchestrates an ordered pipeline of `GraphPass` instances over an `OnnxGraph`,
 * supporting optional fixed-point iteration up to `maxIterations`, fluent pipeline
 * editing (`insertPassBefore`, `insertPassAfter`, `removePass`, `replacePass`),
 * and structured execution reports (`runWithReport`).
 */
export class PassManager {
    private passes: GraphPass[] = [];

    /** Appends `pass` to the pipeline and returns `this` for fluent chaining. */
    public addPass(pass: GraphPass): this {
        this.passes.push(pass);
        return this;
    }

    /**
     * Inserts `pass` immediately before the first registered pass whose `name` matches
     * `targetPassName`. Throws if no matching pass is registered.
     */
    public insertPassBefore(targetPassName: string, pass: GraphPass): this {
        const idx = this.passes.findIndex((p) => p.name === targetPassName);
        if (idx === -1) {
            throw new Error(`PassManager: pass "${targetPassName}" not found.`);
        }
        this.passes.splice(idx, 0, pass);
        return this;
    }

    /**
     * Inserts `pass` immediately after the first registered pass whose `name` matches
     * `targetPassName`. Throws if no matching pass is registered.
     */
    public insertPassAfter(targetPassName: string, pass: GraphPass): this {
        const idx = this.passes.findIndex((p) => p.name === targetPassName);
        if (idx === -1) {
            throw new Error(`PassManager: pass "${targetPassName}" not found.`);
        }
        this.passes.splice(idx + 1, 0, pass);
        return this;
    }

    /**
     * Removes all registered passes whose `name` matches `passName` (or only the first
     * occurrence when `all` is `false`).
     */
    public removePass(passName: string, all: boolean = true): this {
        if (all) {
            this.passes = this.passes.filter((p) => p.name !== passName);
        } else {
            const idx = this.passes.findIndex((p) => p.name === passName);
            if (idx !== -1) {
                this.passes.splice(idx, 1);
            }
        }
        return this;
    }

    /**
     * Replaces the first registered pass whose `name` matches `targetPassName` with `pass`.
     * Throws if no matching pass is registered.
     */
    public replacePass(targetPassName: string, pass: GraphPass): this {
        const idx = this.passes.findIndex((p) => p.name === targetPassName);
        if (idx === -1) {
            throw new Error(`PassManager: pass "${targetPassName}" not found.`);
        }
        this.passes[idx] = pass;
        return this;
    }

    /** Returns the registered passes in execution order. */
    public getPasses(): readonly GraphPass[] {
        return this.passes;
    }

    /** Executes all registered passes on `graph` until convergence or `maxIterations`. */
    public run(
        graph: OnnxGraph.Class,
        historyManager: HistoryManager = new HistoryManager(graph),
        maxIterations: number = 1,
        verbose: boolean = false,
    ): HistoryManager {
        return this.runWithReport(graph, historyManager, maxIterations, verbose).history;
    }

    /**
     * Executes all registered passes on `graph` until convergence or `maxIterations`,
     * returning a structured per-pass execution report alongside the `HistoryManager`.
     */
    public runWithReport(
        graph: OnnxGraph.Class,
        historyManager: HistoryManager = new HistoryManager(graph),
        maxIterations: number = 1,
        verbose: boolean = false,
    ): PassManagerRunReport {
        const entries: PassExecutionEntry[] = [];
        const totalStart = performance.now();
        let iterations = 0;
        let converged = false;

        for (let i = 0; i < maxIterations; i++) {
            iterations = i + 1;
            let changed = false;

            for (const pass of this.passes) {
                if (verbose) console.log(`[PassManager] Running ${pass.name}...`);
                const opCountBefore = countOpsRecursively(graph);
                const patchesBefore = historyManager.getHistory().length;
                const passStart = performance.now();

                const passChanged = pass.run(graph, historyManager);

                const durationMs = performance.now() - passStart;
                const opCountAfter = countOpsRecursively(graph);
                const patchesAdded = historyManager.getHistory().length - patchesBefore;

                entries.push({
                    name: pass.name,
                    iteration: iterations,
                    changed: passChanged,
                    durationMs,
                    patchesAdded,
                    opCountBefore,
                    opCountAfter,
                });

                if (passChanged) {
                    changed = true;
                }
            }

            if (!changed) {
                converged = true;
                if (verbose && maxIterations > 1) {
                    console.log(`[PassManager] Reached fixed point after ${i + 1} iterations.`);
                }
                break;
            }
        }

        return {
            history: historyManager,
            iterations,
            converged,
            totalDurationMs: performance.now() - totalStart,
            passes: entries,
        };
    }
}

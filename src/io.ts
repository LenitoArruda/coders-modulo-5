import path from "node:path";
import { TinyCNN, defaultCnnConfig } from "./thiny-cnn";
import fs from "node:fs";

type TrainedModelArtifact = {
    config: ReturnType<typeof defaultCnnConfig>
    parameters: Record<string, number[]>
};

export function saveModel(
    model: TinyCNN,
    filePath: string
) {
    const artifact: TrainedModelArtifact = {
        config: { ...model.config },
        parameters: {}
    };
    for (const p of model.parameters()) {
        artifact.parameters[p.name] = [...p.data.data];
    }

    fs.mkdirSync(path.dirname(filePath), { recursive: true });
    fs.writeFileSync(filePath, JSON.stringify(artifact, null, 2));
}

export function loadModel(filePath: string): TinyCNN {
    const artifact = JSON.parse(fs.readFileSync(filePath, "utf-8"));

    const model = new TinyCNN(artifact.config);
    for (const p of model.parameters()) {
        const values = artifact.parameters[p.name];
        if (!values) {
            throw new Error(`Missing parameter values for ${p.name}`);
        }

        for (let i = 0; i < values.length; i++) {
            p.data.data[i] = values[i];
        }
    }
    return model;
}
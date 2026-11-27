import { trainsCatVsDog } from "../src/trains";
import path from "node:path";
import ps from "node:process";

const root = ps.cwd();

trainsCatVsDog({
    datasetRoot: path.join(root, "dataset"),
    epochs: 8,
    learningRate: 0.001,
    imageSize: 32,
    modelPath: path.join(root, "models", "cat-vs-dog.json")
}).then(() => {
    console.log("Training completed");
});
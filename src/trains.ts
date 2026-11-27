import { ImageDataset } from "./dataset";
import { defaultCnnConfig, TinyCNN } from "./thiny-cnn";
import { evaluate, trainCnn } from "./training-loop";
import { saveModel } from "./io";
import { loadImageAsTensor } from "./image-loader";

export async function trainsCatVsDog(
    options: {
        datasetRoot: string;
        epochs?: number;
        learningRate?: number;
        imageSize?: number;
        modelPath?: string;
    }
) {
    const dataset = new ImageDataset(
        options.datasetRoot,
        options.imageSize ?? 32
    )

    const trains = dataset.list("train").samples;
    const val = dataset.list("validation").samples;

    const config = defaultCnnConfig();
    const model = new TinyCNN(config);

    await trainCnn(model, dataset, trains, val, {
        epochs: options.epochs ?? 0,
        learningRate: options.learningRate ?? 0.001,
    }
    );

    const test = dataset.list("test").samples;
    if (test.length > 0) {
        const testStats = await evaluate(model, dataset, test);
        console.log(`Test acc: ${(testStats.accuracy * 100).toFixed(2)}%`)
    }

    if (options.modelPath) {
        saveModel(model, options.modelPath);
    }

    return model;
}

export async function predictCatVsDog(
    model: TinyCNN,
    imagePath: string,
    imageSize = 32,
) {
    const image = await loadImageAsTensor(
        imagePath,
        imageSize
    )
    const dog = model.forward(image).get(0, 0)
    return {
        cat: 1 - dog,
        dog,
        label: dog >= 0.5 ? "DOG" : "CAT"
    }
}

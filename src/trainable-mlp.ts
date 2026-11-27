import { ReLU, Sigmoid } from "./activation";
import { BinaryCrossEntropy } from "./bce";
import { Dense } from "./dense";
import { Adam } from "./adam";
import { Tensor } from "./tensor";
import { Example, Parameter } from "./types";
import { randomMatrix } from "./utils";

type TrainableLayer = {
    forward: (input: Tensor) => Tensor;
    backward: (gradOutput: Tensor) => Tensor;
};

export class TrainableMLP {
    dense1: Dense;
    dense2: Dense;
    relu: ReLU;
    sigmoid: Sigmoid;
    layers: TrainableLayer[];
    lossFn: BinaryCrossEntropy;
    optimizer: Adam;
    lastLoss = 0;

    constructor(
        inputSize: number,
        hiddenSize: number,
        seed = 42,
        learningRate = 0.5
    ) {
        this.dense1 = new Dense(
            randomMatrix(inputSize, hiddenSize, seed),
            Tensor.zeros([hiddenSize])
        );

        this.dense2 = new Dense(
            randomMatrix(hiddenSize, 1, seed + 1),
            Tensor.zeros([1])
        );

        this.relu = new ReLU();
        this.sigmoid = new Sigmoid();
        this.layers = [this.dense1, this.relu, this.dense2, this.sigmoid];
        this.lossFn = new BinaryCrossEntropy();
        this.optimizer = new Adam(learningRate);
    }

    trainStep(example: Example): number {
        const pred = this.forward(example.inputs);
        this.backward(pred, example.target);
        this.optimizer.step(this.parameters());

        return this.lastLoss
    }

    forward(input: Tensor): Tensor {
        let x = input;
        for (const layer of this.layers) {
            x = layer.forward(x);
        }
        return x;
    }

    backward(pred: Tensor, target: Tensor): void {
        this.lastLoss = this.lossFn.foward(pred, target);
        let grad = this.lossFn.backward();
        for (let i = this.layers.length - 1; i >= 0; i--) {
            grad = this.layers[i].backward(grad);
        }
    }

    parameters(): Parameter[] {
        return [
            { name: "dense1.weight", data: this.dense1.weights, grad: this.dense1.gradWeights! },
            { name: "dense1.bias", data: this.dense1.bias, grad: this.dense1.gradBias! },
            { name: "dense2.weight", data: this.dense2.weights, grad: this.dense2.gradWeights! },
            { name: "dense2.bias", data: this.dense2.bias, grad: this.dense2.gradBias! }
        ]
    }
}
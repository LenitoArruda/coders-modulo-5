import { Neuron } from "./neuron";
import { BinaryCrossEntropy } from "./bce";
import { Tensor } from "./tensor";

type Output = {
    weightGrads: number[];
    biasGrad: number;
}

const EPISILON = 1e-5;
const bce = new BinaryCrossEntropy();

export function numericGradientsForNeuron(
    neuron: Neuron,
    inputs: number[],
    target: number,

): Output {
    const lossFn = (n: Neuron) => {
        const prediction = n.foward(inputs);
        const predictionTensor = new Tensor(new Float64Array([prediction]), [1, 1]);
        const targetTensor = new Tensor(new Float64Array([target]), [1, 1]);
        return bce.foward(predictionTensor, targetTensor);
    }

    const weightGrads: number[] = [];

    for (let i = 0; i < neuron.weights.length; i++) {
        const originalWeight = neuron.weights[i];

        neuron.weights[i] = originalWeight + EPISILON;
        const lossPlus = lossFn(neuron);

        neuron.weights[i] = originalWeight - EPISILON;
        const lossMinus = lossFn(neuron);

        const grad = (lossPlus - lossMinus) / (2 * EPISILON);
        weightGrads.push(grad);
    }

    const originalBias = neuron.bias;

    neuron.bias = originalBias + EPISILON;
    const lossPlus = lossFn(neuron);

    neuron.bias = originalBias - EPISILON;
    const lossMinus = lossFn(neuron);

    const biasGrad = (lossPlus - lossMinus) / (2 * EPISILON);

    return {
        weightGrads,
        biasGrad
    }
}
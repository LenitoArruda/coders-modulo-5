import { Neuron } from "./neuron";

type Example = {
    inputs: number[];
    target: number;
    name?: string;
};

export function sigmoid(x: number): number {
    // Função que trasforma quaquer numero em um valor entre 0 e 1
    return 1 / (1 + Math.exp(-x));
}

export function accuracy(
    neuron: Neuron,
    examples: Example[],
    threshold = 0.5 // converter a previsão em um valor binário (0 ou 1)
) {

    let correct = 0;
    for (const example of examples) {
        const prediction = neuron.foward(example.inputs);
        const guessed = prediction >= threshold ? 1 : 0;
        if (guessed === example.target) {
            correct++;
        }
    }

    return correct / examples.length;
}

export function clamp(x: number, min: number, max: number): number {
    return Math.max(min, Math.min(max, x));
}
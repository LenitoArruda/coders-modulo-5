import { Tensor } from "./tensor";

export interface Example {
    inputs: Tensor; // feature vector
    target: Tensor; // ground truth value
}

export type Parameter = {
    name: string;
    data: Tensor;
    grad: Tensor;
}

export type Nullable<T> = T | null;

export interface Conv2DOptions {
    stride?: number;
    padding?: number;
    seed?: number;
}
import { Tensor } from "./tensor";
import { Parameter } from "./types";

export class Adam {
    private t = 0;
    private m: Map<string, Tensor> = new Map();
    private v: Map<string, Tensor> = new Map();

    constructor(
        private lr: number,
        private beta1 = 0.9,
        private beta2 = 0.999,
        private eps = 1e-8
    ) {
    }

    step(params: Parameter[]) {
        this.t++;
        for (const p of params) {
            if (p.grad === null) {
                throw new Error(`Gradient for parameter ${p.name} is null`);
            }

            if (!this.m.has(p.name)) {
                this.m.set(p.name, Tensor.zeros(p.data.shape));
                this.v.set(p.name, Tensor.zeros(p.data.shape));
            }

            const m = this.m.get(p.name)!;
            const v = this.v.get(p.name)!;
            const g = p.grad;

            for (let i = 0; i < p.data.data.length; i++) {
                const gi = g.data[i];

                m.data[i] = this.beta1 * m.data[i] + (1 - this.beta1) * gi;
                v.data[i] = this.beta2 * v.data[i] + (1 - this.beta2) * gi ** 2;

                const mHat = m.data[i] / (1 - Math.pow(this.beta1, this.t));
                const vHat = v.data[i] / (1 - Math.pow(this.beta2, this.t));

                p.data.data[i] = p.data.data[i] - (this.lr * mHat) / (Math.sqrt(vHat) + this.eps);
                g.data[i] = 0;
            }
        }
    }
}
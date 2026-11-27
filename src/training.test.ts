import { strict as assert } from "node:assert";
import { test } from "node:test";
import { ReLU } from "./activation";
import { Adam } from "./adam";
import { Dense } from "./dense";
import { MaxPool2D } from "./maxPool2x2Window";
import { Tensor } from "./tensor";
import { defaultCnnConfig, TinyCNN } from "./thiny-cnn";

test("tensor indexing uses row-major strides in multiple dimensions", () => {
    const tensor = Tensor.zeros([2, 3, 4]);
    tensor.set(42, 1, 2, 3);
    assert.equal(tensor.data[23], 42);
    assert.equal(tensor.get(1, 2, 3), 42);
    assert.equal(tensor.get(0, 0, 0), 0);
    assert.deepEqual(
        [...Tensor.fromMatrix([[1, 2], [3, 4]]).matmul(Tensor.fromMatrix([[5], [6]])).data],
        [17, 39],
    );
});

test("ReLU backward handles multidimensional tensors", () => {
    const relu = new ReLU();
    relu.forward(new Tensor(new Float64Array([-1, 2, 3, -4]), [1, 2, 2]));
    assert.deepEqual([...relu.backward(new Tensor(new Float64Array([1, 1, 1, 1]), [1, 2, 2])).data], [0, 1, 1, 0]);
});

test("max pooling backward routes and accumulates gradients at maxima", () => {
    const pool = new MaxPool2D(2, 1);
    const input = new Tensor(new Float64Array([1, 2, 1, 2, 9, 2, 1, 2, 1]), [1, 3, 3]);
    assert.deepEqual([...pool.forward(input).data], [9, 9, 9, 9]);
    const grad = new Tensor(new Float64Array([1, 2, 3, 4]), [1, 2, 2]);
    assert.deepEqual([...pool.backward(grad).data], [0, 0, 0, 0, 10, 0, 0, 0, 0]);
});

test("dense forward and backward use the same weight layout", () => {
    const dense = new Dense(
        new Tensor(new Float64Array([1, 2, 3, 4, 5, 6]), [2, 3]),
        Tensor.zeros([3]),
    );
    assert.deepEqual([...dense.forward(new Tensor(new Float64Array([2, 3]), [1, 2])).data], [14, 19, 24]);
    assert.deepEqual([...dense.backward(new Tensor(new Float64Array([1, 2, 3]), [3])).data], [14, 32]);
    assert.deepEqual([...dense.gradWeights!.data], [2, 4, 6, 3, 6, 9]);
});

test("CNN forward and training step stay finite", () => {
    const config = { ...defaultCnnConfig(), inputHeight: 8, inputWidth: 8 };
    const model = new TinyCNN(config);
    const image = new Tensor(Float64Array.from({ length: 3 * 8 * 8 }, (_, i) => (i % 256) / 255), [3, 8, 8]);
    const label = Tensor.fromMatrix([[1]]);
    const prediction = model.forward(image);
    assert.ok(Number.isFinite(prediction.data[0]));
    model.backward(prediction, label);
    assert.ok(Number.isFinite(model.lastLoss));
    const params = model.parameters();
    assert.ok(params.every((p) => p.grad.data.every(Number.isFinite)));
    new Adam(0.001).step(params);
    assert.ok(params.every((p) => p.data.data.every(Number.isFinite)));
    assert.ok(Number.isFinite(model.forward(image).data[0]));
});

import { loadModel } from "../src/io";
import { predictCatVsDog } from "../src/trains";

const imagePath = process.argv[2]

const model = loadModel("models/cat-vs-dog.json")
predictCatVsDog(
    model,
    imagePath,
    32
).then(result => {
    console.log(`Based on my prediction: Cat (${(result.cat * 100).toFixed(1)}%) vs Dog (${(result.dog * 100).toFixed(1)}%):`)
    console.log(`I have detected a ${result.label}`)
});

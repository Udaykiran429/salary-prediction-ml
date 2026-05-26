const tf = require('@tensorflow/tfjs');
const fs = require('fs');
const Papa = require('papaparse');

// Read dataset
const file = fs.readFileSync('salary.csv', 'utf8');

// Parse CSV
const parsed = Papa.parse(file, {
    header: true,
    dynamicTyping: true,
    skipEmptyLines: true
});

// Clean data
const data = parsed.data.filter(row =>
    row.YearsExperience !== undefined &&
    row.Salary !== undefined
);

console.log("Dataset Rows:", data.length);

// Prepare arrays
const xs = data.map(row => Number(row.YearsExperience));
const ys = data.map(row => Number(row.Salary));

// Convert directly into tensors
const xTrain = tf.tensor2d(xs, [xs.length, 1]);
const yTrain = tf.tensor2d(ys, [ys.length, 1]);

// Build model
const model = tf.sequential();

model.add(tf.layers.dense({
    units: 1,
    inputShape: [1]
}));

// Compile model
model.compile({
    optimizer: tf.train.sgd(0.001),
    loss: 'meanSquaredError'
});

// Train model
async function run() {

    console.log("Training Started...");

    await model.fit(xTrain, yTrain, {
        epochs: 100
    });

    console.log("Training Completed!");

    // Manual Predictions
    console.log("\nSalary Predictions:\n");

    const testValues = [1, 2, 3, 5, 7];

    for (let exp of testValues) {

        const input = tf.tensor2d([exp], [1, 1]);

        const prediction = model.predict(input);

        const salary = prediction.dataSync()[0];

        console.log(
            `${exp} Years Experience => Predicted Salary: ${salary.toFixed(2)}`
        );
    }

    // RMSE Calculation
    const predictions = [];

    for (let exp of xs) {

        const input = tf.tensor2d([exp], [1, 1]);

        const pred = model.predict(input);

        predictions.push(pred.dataSync()[0]);
    }

    let mse = 0;

    for (let i = 0; i < ys.length; i++) {

        mse += Math.pow(predictions[i] - ys[i], 2);
    }

    mse = mse / ys.length;

    const rmse = Math.sqrt(mse);

    console.log("\nRMSE:", rmse.toFixed(2));

    // R2 Score
    const meanSalary =
        ys.reduce((a, b) => a + b, 0) / ys.length;

    let ssTotal = 0;
    let ssResidual = 0;

    for (let i = 0; i < ys.length; i++) {

        ssTotal += Math.pow(
            ys[i] - meanSalary,
            2
        );

        ssResidual += Math.pow(
            ys[i] - predictions[i],
            2
        );
    }

    const r2 = 1 - (ssResidual / ssTotal);

    console.log("R2 Score:", r2.toFixed(4));
}

run();
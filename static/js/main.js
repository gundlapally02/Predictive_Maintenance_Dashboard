document.addEventListener("DOMContentLoaded", function () {
    const predictBtn = document.getElementById("predict-btn");
    const explainBtn = document.getElementById("explain-btn");
    const machineSelect = document.getElementById("machine-select");
    const toggleDarkBtn = document.getElementById("toggle-dark");

    const predictionResult = document.getElementById("prediction-result");
    const probabilityResult = document.getElementById("probability-result");
    const explanationResult = document.getElementById("explanation-result");

    let historyChart;

    // Predict function
    predictBtn.addEventListener("click", async () => {
        const temperature = parseFloat(document.getElementById("temperature").value);
        const vibration = parseFloat(document.getElementById("vibration").value);
        const pressure = parseFloat(document.getElementById("pressure").value);

        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ temperature, vibration, pressure })
        });

        const result = await response.json();
        predictionResult.textContent = `Prediction: ${result.prediction === 1 ? "⚠️ Failure" : "✅ Healthy"}`;
        probabilityResult.textContent = `Probabilities → Healthy: ${result.probability[0].toFixed(2)}, Failure: ${result.probability[1].toFixed(2)}`;
    });

    // Explain function
    explainBtn.addEventListener("click", async () => {
        const temperature = parseFloat(document.getElementById("temperature").value);
        const vibration = parseFloat(document.getElementById("vibration").value);
        const pressure = parseFloat(document.getElementById("pressure").value);

        explanationResult.textContent = "⏳ Generating explanation...";

        const response = await fetch("/explain", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ temperature, vibration, pressure })
        });

        const result = await response.json();
        explanationResult.textContent = result.explanation;
    });

    // Load sensor history
    async function loadHistory(machineId) {
        const response = await fetch(`/sensor_history?machine_id=${machineId}`);
        const data = await response.json();

        if (historyChart) historyChart.destroy();

        const ctx = document.getElementById("historyChart").getContext("2d");
        historyChart = new Chart(ctx, {
            type: "line",
            data: {
                labels: data.time,
                datasets: [
                    {
                        label: "Temperature (°C)",
                        data: data.temperature,
                        borderColor: "red",
                        fill: false
                    },
                    {
                        label: "Vibration (mm/s)",
                        data: data.vibration,
                        borderColor: "blue",
                        fill: false
                    },
                    {
                        label: "Pressure (bar)",
                        data: data.pressure,
                        borderColor: "green",
                        fill: false
                    }
                ]
            },
            options: {
                responsive: true,
                plugins: { legend: { position: "top" } }
            }
        });
    }

    machineSelect.addEventListener("change", () => {
        loadHistory(machineSelect.value);
    });

    // Dark mode toggle
    toggleDarkBtn.addEventListener("click", () => {
        document.body.classList.toggle("dark-mode");
        toggleDarkBtn.textContent = document.body.classList.contains("dark-mode")
            ? "☀️ Light Mode"
            : "🌙 Dark Mode";
    });

    // Load default machine
    loadHistory(1);
});

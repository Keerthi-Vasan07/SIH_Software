document.addEventListener('DOMContentLoaded', () => {

    // --- IMPORTANT DATA NOTE ---
    // Your MATLAB script (v8.7) does not save accuracies or current conditions to a file.
    // These values are placeholders based on your recent results.
    // To make this fully automatic, the MATLAB script would need to be updated to save this data.
    const placeholderData = {
        svm_accuracy: 98.54,
        rf_accuracy: 96.67,
        current_conditions: {
            soil_moisture: 27,
            temperature: 41,
            humidity: 55
        }
    };

    // Update the static placeholder values
    document.getElementById('svm-accuracy').innerText = `${placeholderData.svm_accuracy} %`;
    document.getElementById('rf-accuracy').innerText = `${placeholderData.rf_accuracy} %`;
    document.getElementById('soil-moisture').innerText = `${placeholderData.current_conditions.soil_moisture} %`;

    // --- Fetch data that IS saved by the MATLAB script ---
    fetch('output/predictions.txt')
        .then(response => {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            return response.text();
        })
        .then(text => {
            const lines = text.trim().split('\n');
            const predictionLine = lines[0] || '';
            const recommendationLine = lines[1] || 'No recommendation found.';

            // Extract the risk word (e.g., "Fungal") from the first line
            const riskMatch = predictionLine.match(/risk of (.*?)\./);
            const risk = riskMatch ? riskMatch[1] : 'Unknown';

            // Update the dashboard with fetched data
            document.getElementById('predicted-risk').innerText = risk;
            document.getElementById('recommendation-text').innerText = recommendationLine;
        })
        .catch(error => {
            console.error('Error fetching predictions:', error);
            document.getElementById('predicted-risk').innerText = 'Error';
            document.getElementById('recommendation-text').innerText = 'Could not load prediction file. Please ensure MATLAB script ran successfully.';
        });

    // --- Initialize Gauges ---
    const gaugeOptions = {
        angle: -0.2,
        lineWidth: 0.2,
        radiusScale: 0.9,
        pointer: { length: 0.5, strokeWidth: 0.035, color: '#e6edf3' },
        limitMax: false,
        limitMin: false,
        strokeColor: '#30363d',
        generateGradient: true,
        highDpiSupport: true
    };

    // Temperature Gauge
    const tempGauge = new Gauge(document.getElementById('temp-gauge')).setOptions(gaugeOptions);
    tempGauge.maxValue = 50;
    tempGauge.setOptions({ staticZones: [{strokeStyle: "#58a6ff", min: 0, max: 25}, {strokeStyle: "#FFDD00", min: 25, max: 35}, {strokeStyle: "#F03E3E", min: 35, max: 50}] });
    tempGauge.set(placeholderData.current_conditions.temperature);

    // Humidity Gauge
    const humidityGauge = new Gauge(document.getElementById('humidity-gauge')).setOptions(gaugeOptions);
    humidityGauge.maxValue = 100;
    humidityGauge.setOptions({ staticZones: [{strokeStyle: "#F03E3E", min: 0, max: 40}, {strokeStyle: "#30B32D", min: 40, max: 70}, {strokeStyle: "#FFDD00", min: 70, max: 100}] });
    humidityGauge.set(placeholderData.current_conditions.humidity);
});
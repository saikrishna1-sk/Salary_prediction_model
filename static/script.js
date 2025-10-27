async function predict() {
    const inputs = {
        age: parseInt(document.getElementById('age').value),
        education: document.getElementById('education').value,
        occupation: document.getElementById('occupation').value,
        "hours-per-week": parseInt(document.getElementById('hours-per-week').value),
        gender: document.getElementById('gender').value
    };

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(inputs)
        });

        const result = await response.json();
        if (result.error) {
            document.getElementById("result").innerText = "⚠️ Error: " + result.error;
        } else {
            document.getElementById("result").innerText =
                "💰 Predicted Salary: Rs" + result.predicted_salary.toLocaleString();
        }
    } catch (err) {
        document.getElementById("result").innerText = "⚠️ Error: " + err.message;
    }
}

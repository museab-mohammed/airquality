const { useState, useEffect } = React;

function App() {
    const [features, setFeatures] = useState([]);
    const [formData, setFormData] = useState({});
    const [prediction, setPrediction] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);
    const [status, setStatus] = useState("checking"); // checking, ready, error

    useEffect(() => {
        // Fetch required features from backend
        fetch('http://localhost:8000/features')
            .then(res => {
                if (!res.ok) throw new Error("Model not trained or backend offline.");
                return res.json();
            })
            .then(data => {
                setFeatures(data.features || []);
                const initialData = {};
                (data.features || []).forEach(f => initialData[f] = "");
                setFormData(initialData);
                setStatus("ready");
            })
            .catch(err => {
                console.error(err);
                setError("Unable to connect to the backend. Please ensure the model is trained and the FastAPI server is running on port 8000.");
                setStatus("error");
            });
    }, []);

    const handleChange = (e) => {
        setFormData({
            ...formData,
            [e.target.name]: e.target.value
        });
    };

    const getAQIStatus = (aqi) => {
        if (aqi <= 50) return { text: "Good", class: "status-good" };
        if (aqi <= 100) return { text: "Moderate", class: "status-moderate" };
        if (aqi <= 200) return { text: "Unhealthy", class: "status-unhealthy" };
        return { text: "Hazardous", class: "status-hazardous" };
    };

    const handleSubmit = async (e) => {
        e.preventDefault();
        setLoading(true);
        setError(null);
        setPrediction(null);

        try {
            const res = await fetch('http://localhost:8000/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(formData)
            });

            if (!res.ok) {
                const errData = await res.json();
                throw new Error(errData.detail || "Prediction failed");
            }

            const data = await res.json();
            setPrediction(data.prediction);
        } catch (err) {
            setError(err.message);
        } finally {
            setLoading(false);
        }
    };

    if (status === "checking") {
        return (
            <div className="container">
                <div className="header">
                    <h1>AirSense AI</h1>
                    <p>Checking backend connection...</p>
                </div>
                <div className="card" style={{ textAlign: 'center' }}>
                    <div className="loader"></div>
                </div>
            </div>
        );
    }

    if (status === "error") {
        return (
            <div className="container">
                <div className="header">
                    <h1>AirSense AI</h1>
                    <p>System Offline</p>
                </div>
                <div className="card">
                    <p style={{ color: 'var(--unhealthy)', textAlign: 'center' }}>{error}</p>
                </div>
            </div>
        );
    }

    return (
        <div className="container">
            <div className="header">
                <h1>AirSense AI</h1>
                <p>Advanced Air Quality Prediction</p>
            </div>
            
            <div className="card">
                <form onSubmit={handleSubmit} className="form-grid">
                    {features.map(feature => (
                        <div className="input-group" key={feature}>
                            <label htmlFor={feature}>{feature.toUpperCase()}</label>
                            <input
                                type="number"
                                step="any"
                                id={feature}
                                name={feature}
                                value={formData[feature]}
                                onChange={handleChange}
                                required
                                placeholder={`Enter ${feature.toUpperCase()}`}
                            />
                        </div>
                    ))}
                    
                    <button type="submit" className="btn-predict" disabled={loading}>
                        {loading ? <div className="loader"></div> : "Predict AQI"}
                    </button>
                </form>

                {error && <p style={{ color: 'var(--unhealthy)', marginTop: '1rem', textAlign: 'center' }}>{error}</p>}

                {prediction !== null && (
                    <div className="result-box">
                        <p style={{ color: 'var(--text-muted)' }}>PREDICTED AQI</p>
                        <div className={`result-value ${getAQIStatus(prediction).class}`}>
                            {Math.round(prediction)}
                        </div>
                        <div className={`result-status ${getAQIStatus(prediction).class}`}>
                            {getAQIStatus(prediction).text}
                        </div>
                    </div>
                )}
            </div>
        </div>
    );
}

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(<App />);

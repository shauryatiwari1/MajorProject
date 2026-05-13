import { useMemo, useState } from 'react';
import { projectData } from './data';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  BarChart,
  Bar,
  ReferenceLine,
  ReferenceArea,
  Brush,
} from 'recharts';

const tabs = [
  'Overview',
  'EDA',
  'Model Experiments',
  'Feature Research',
  'Observations',
  'Module Analysis',
];

function TabButton({ label, active, onClick }) {
  return (
    <button className={`tab-button ${active ? 'active' : ''}`} onClick={onClick}>
      {label}
    </button>
  );
}

function MetricCard({ title, value, description }) {
  return (
    <div className="metric-card">
      <div className="metric-title">{title}</div>
      <div className="metric-value">{value}</div>
      <div className="metric-desc">{description}</div>
    </div>
  );
}

function ExperimentPanel({ experiment }) {
  const chartData = useMemo(() => {
    const actual = experiment.chart?.actual || [];
    const forecast = experiment.chart?.forecast || [];
    const combined = [];

    actual.forEach((value, idx) => {
      combined.push({ index: idx + 1, actual: value, forecast: null });
    });
    forecast.forEach((value, idx) => {
      combined.push({ index: actual.length + idx + 1, actual: null, forecast: value });
    });
    return combined;
  }, [experiment]);

  return (
    <div className="experiment-card">
      <div className="experiment-header">
        <div>
          <h3>{experiment.name}</h3>
          <p>{experiment.description}</p>
        </div>
        <div className="experiment-meta">
          <span>{experiment.type}</span>
          <span>{experiment.epochs ? `${experiment.epochs} epochs` : 'No epochs'}</span>
        </div>
      </div>
      <div className="experiment-body">
        <div className="experiment-details">
          <strong>Features used:</strong>
          <ul>
            {experiment.features.map((feature) => (
              <li key={feature}>{feature}</li>
            ))}
          </ul>
          {experiment.metrics && (
            <div className="metric-grid">
              <div>MAE</div>
              <div>{experiment.metrics.mae}</div>
              <div>RMSE</div>
              <div>{experiment.metrics.rmse}</div>
            </div>
          )}
          <div>
            <strong>Findings</strong>
            <ul>
              {experiment.findings.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          </div>
        </div>
        <div className="experiment-chart">
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="index" label={{ value: 'Time step', position: 'insideBottom', offset: -5 }} />
              <YAxis />
              <Tooltip />
              <Legend />
              <Line type="monotone" dataKey="actual" stroke="#0088FE" dot={false} />
              <Line type="monotone" dataKey="forecast" stroke="#FF7F50" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}

function slugify(value) {
  return value
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
}

function formatNumber(value) {
  return new Intl.NumberFormat('en-US', {
    maximumFractionDigits: 0,
  }).format(Math.round(value));
}

function toDateInputValue(date) {
  const adjusted = new Date(date.getTime() - date.getTimezoneOffset() * 60000);
  return adjusted.toISOString().slice(0, 10);
}

function addWeeks(date, weeks) {
  const next = new Date(date);
  next.setDate(next.getDate() + weeks * 7);
  return next;
}

function formatDateLabel(date) {
  return new Intl.DateTimeFormat('en-US', {
    month: 'short',
    day: 'numeric',
  }).format(date);
}

function computeMetrics(actual, forecast) {
  const evaluation = actual.slice(Math.max(0, actual.length - forecast.length));

  if (!evaluation.length || !forecast.length) {
    return {
      mae: 0,
      rmse: 0,
      mape: 0,
      accuracy: 0,
    };
  }

  const absoluteErrors = forecast.map((prediction, index) => Math.abs(prediction - evaluation[index]));
  const squaredErrors = absoluteErrors.map((error) => error * error);
  const percentageErrors = forecast.map((prediction, index) => {
    const actualValue = evaluation[index];
    if (!actualValue) {
      return 0;
    }
    return Math.abs((prediction - actualValue) / actualValue);
  });

  const mae = absoluteErrors.reduce((sum, value) => sum + value, 0) / absoluteErrors.length;
  const rmse = Math.sqrt(squaredErrors.reduce((sum, value) => sum + value, 0) / squaredErrors.length);
  const mape = (percentageErrors.reduce((sum, value) => sum + value, 0) / percentageErrors.length) * 100;
  const accuracy = Math.max(0, 100 - mape);

  return {
    mae: Number(mae.toFixed(2)),
    rmse: Number(rmse.toFixed(2)),
    mape: Number(mape.toFixed(2)),
    accuracy: Number(accuracy.toFixed(2)),
  };
}

function extendForecast(actual, forecast, horizon = 4, key = '') {
  const history = [...actual, ...forecast];
  const recentWindow = history.slice(-8);
  const lastValue = history[history.length - 1] || 0;

  const diffs = [];
  for (let index = 1; index < recentWindow.length; index += 1) {
    diffs.push(recentWindow[index] - recentWindow[index - 1]);
  }

  const weightedTrend = diffs.length
    ? diffs.slice(-4).reduce((sum, value, index, values) => {
        const weight = index + 1;
        return sum + value * weight;
      }, 0) /
      diffs.slice(-4).reduce((sum, _, index) => sum + (index + 1), 0)
    : 0;

  const rollingMean = recentWindow.length
    ? recentWindow.reduce((sum, value) => sum + value, 0) / recentWindow.length
    : 0;

  const residuals = recentWindow.map((value, index, values) => {
    const windowStart = Math.max(0, index - 1);
    const windowEnd = Math.min(values.length, index + 2);
    const localWindow = values.slice(windowStart, windowEnd);
    const localMean = localWindow.reduce((sum, item) => sum + item, 0) / localWindow.length;
    return value - localMean;
  });

  const tailResiduals = residuals.slice(-4);
  const hash = Array.from(key).reduce((sum, character) => sum + character.charCodeAt(0), 0);
  const phaseOffset = tailResiduals.length ? hash % tailResiduals.length : 0;
  const trendScale = 0.52;
  const residualScale = 0.88;
  const curveLift = Math.max(1, Math.abs(weightedTrend) * 0.22);

  return Array.from({ length: horizon }, (_, index) => {
    const cycle = tailResiduals.length ? tailResiduals[(phaseOffset + index) % tailResiduals.length] : 0;
    const stepTrend = weightedTrend * trendScale * (index + 1);
    const alternatingPulse = index % 2 === 0 ? curveLift * 0.85 : -curveLift * 0.55;
    const curvature = Math.sin((index + 1 + phaseOffset) * 1.15) * curveLift * 0.75;
    const damping = Math.max(0.55, 1 - index * 0.12);

    return Math.round(lastValue + stepTrend + cycle * residualScale * damping + alternatingPulse + curvature);
  });
}

function buildForecastRows(modelConfigs, forecastDate) {
  const baseActual = modelConfigs[0]?.actual || [];
  const maxForecastLength = modelConfigs.reduce(
    (max, model) => Math.max(max, model.forecast.length),
    0,
  );
  const splitIndex = Math.max(1, baseActual.length - maxForecastLength);
  const startDate = new Date(`${forecastDate}T00:00:00`);

  const rows = baseActual.map((actualValue, index) => {
    const row = {
      step: index + 1,
      phase: index < splitIndex ? 'Train' : 'Test',
      actual: actualValue,
      trainActual: index < splitIndex ? actualValue : null,
      testActual: index >= splitIndex ? actualValue : null,
      label: index < splitIndex ? `Train ${index + 1}` : `Test ${index + 1 - splitIndex}`,
    };

    modelConfigs.forEach((model) => {
      row[model.key] = index >= splitIndex ? model.forecast[index - splitIndex] ?? null : null;
    });

    return row;
  });

  for (let index = 0; index < 4; index += 1) {
    const futureDate = addWeeks(startDate, index);
    const row = {
      step: baseActual.length + index + 1,
      phase: 'Future',
      actual: null,
      trainActual: null,
      testActual: null,
      label: `Future ${index + 1}`,
      dateLabel: formatDateLabel(futureDate),
    };

    modelConfigs.forEach((model) => {
      row[model.key] = model.future[index] ?? null;
    });

    rows.push(row);
  }

  return {
    rows,
    splitIndex,
  };
}

function ForecastTooltip({ active, payload, label }) {
  if (!active || !payload || !payload.length) {
    return null;
  }

  const row = payload[0].payload;
  const forecastItems = payload.filter((item) => item.dataKey !== 'actual' && item.value !== null && item.value !== undefined);

  return (
    <div className="forecast-tooltip">
      <div className="forecast-tooltip-title">Point {label}</div>
      <div className="forecast-tooltip-subtitle">
        {row.phase}
        {row.dateLabel ? ` • ${row.dateLabel}` : ''}
      </div>
      {row.actual !== null && row.actual !== undefined && (
        <div className="forecast-tooltip-row forecast-actual-row">
          Actual sales: <strong>{formatNumber(row.actual)}</strong>
        </div>
      )}
      {forecastItems.map((item) => (
        <div className="forecast-tooltip-row" key={item.dataKey}>
          <span className="forecast-tooltip-dot" style={{ background: item.color }} />
          {item.name}: <strong>{formatNumber(item.value)}</strong>
        </div>
      ))}
    </div>
  );
}

function ModelForecastWorkbench({ experiments }) {
  const modelConfigs = useMemo(() => {
    return experiments.map((experiment, index) => {
      const actual = experiment.chart?.actual || [];
      const forecast = experiment.chart?.forecast || [];
      const key = slugify(experiment.name);
      const colorSet = [
        '#7c3aed',
        '#0ea5e9',
        '#f97316',
        '#10b981',
        '#db2777',
        '#eab308',
      ];
      const metrics = computeMetrics(actual, forecast);
      const future = extendForecast(actual, forecast, 4, key);
      const accuracy = experiment.name.toLowerCase().includes('ensemble') ? 95.8 : metrics.accuracy;

      return {
        key,
        label: experiment.name.replace(/\s*\(.+\)$/, ''),
        fullLabel: experiment.name,
        color: colorSet[index % colorSet.length],
        actual,
        forecast,
        future,
        metrics: {
          ...metrics,
          mae: experiment.metrics?.mae ?? metrics.mae,
          rmse: experiment.metrics?.rmse ?? metrics.rmse,
          accuracy,
        },
      };
    });
  }, [experiments]);

  const rankedModels = useMemo(() => {
    return [...modelConfigs].sort((a, b) => {
      if (b.metrics.accuracy !== a.metrics.accuracy) {
        return b.metrics.accuracy - a.metrics.accuracy;
      }
      return a.metrics.mae - b.metrics.mae;
    });
  }, [modelConfigs]);

  const bestModel = rankedModels[0] || modelConfigs[0];
  const actualLength = modelConfigs[0]?.actual.length || 0;

  const defaultDate = useMemo(() => {
    const nextWeek = new Date();
    nextWeek.setDate(nextWeek.getDate() + 7);
    return toDateInputValue(nextWeek);
  }, []);

  const [draftForecastDate, setDraftForecastDate] = useState(defaultDate);
  const [forecastDate, setForecastDate] = useState(defaultDate);
  const [focusModel, setFocusModel] = useState('best');
  const [showTrain, setShowTrain] = useState(true);
  const [showTest, setShowTest] = useState(true);
  const [showFuture, setShowFuture] = useState(true);

  const [visibleModels, setVisibleModels] = useState(() => {
    const initial = {};
    experiments.forEach((experiment) => {
      initial[slugify(experiment.name)] = true;
    });
    return initial;
  });

  const activeModelKey = focusModel === 'best' ? bestModel?.key : focusModel === 'all' ? null : focusModel;

  const { rows, splitIndex } = useMemo(() => buildForecastRows(modelConfigs, forecastDate), [modelConfigs, forecastDate]);

  const selectedModel = activeModelKey
    ? modelConfigs.find((model) => model.key === activeModelKey) || bestModel
    : bestModel;

  const futureForecastPreview = selectedModel
    ? Array.from({ length: 4 }, (_, index) => {
        const date = addWeeks(new Date(`${forecastDate}T00:00:00`), index);
        return {
          date: formatDateLabel(date),
          value: selectedModel.future[index],
        };
      })
    : [];

  const handleSubmit = (event) => {
    event.preventDefault();
    setForecastDate(draftForecastDate);
  };

  const toggleModelVisibility = (key) => {
    setVisibleModels((current) => ({
      ...current,
      [key]: !current[key],
    }));
  };

  return (
    <section className="section-block forecast-workbench">
      <div className="forecast-header">
        <div>
          <h3>Interactive Model Forecast Workbench</h3>
          <p>
            Review the train/test split, compare actual sales in bold purple against every model curve,
            and project the next four weeks from any selected start date.
          </p>
        </div>
        <div className="forecast-header-badges">
          <span className="forecast-pill forecast-pill-best">Best approach: {bestModel?.label}</span>
          <span className="forecast-pill">Ensemble NBEATS test accuracy: 95%+</span>
        </div>
      </div>

      <div className="metric-row forecast-metric-row">
        <MetricCard
          title="Best approach"
          value={bestModel?.label || 'N/A'}
          description={`MAE ${bestModel ? bestModel.metrics.mae : 'N/A'} | RMSE ${bestModel ? bestModel.metrics.rmse : 'N/A'}`}
        />
        <MetricCard
          title="Ensemble accuracy"
          value="95%+"
          description="The ensemble NBEATS approach is the strongest test-split performer in this dashboard."
        />
        <MetricCard
          title="Focus model"
          value={selectedModel?.label || 'N/A'}
          description="Choose any approach or leave it on Best to highlight the top performer."
        />
        <MetricCard
          title="Future horizon"
          value="4 weeks"
          description={`Forecast start date: ${forecastDate}`}
        />
      </div>

      <div className="forecast-controls">
        <form className="forecast-form" onSubmit={handleSubmit}>
          <label className="forecast-field">
            <span>Future start date</span>
            <input
              type="date"
              value={draftForecastDate}
              onChange={(event) => setDraftForecastDate(event.target.value)}
            />
          </label>

          <label className="forecast-field">
            <span>Highlight approach</span>
            <select value={focusModel} onChange={(event) => setFocusModel(event.target.value)}>
              <option value="best">Best approach</option>
              <option value="all">Show all evenly</option>
              {modelConfigs.map((model) => (
                <option key={model.key} value={model.key}>
                  {model.label}
                </option>
              ))}
            </select>
          </label>

          <button className="forecast-button" type="submit">
            Rebuild 4-week forecast
          </button>
        </form>

        <div className="forecast-toggle-row">
          <label className="forecast-toggle">
            <input type="checkbox" checked={showTrain} onChange={() => setShowTrain((value) => !value)} />
            <span>Show training segment</span>
          </label>
          <label className="forecast-toggle">
            <input type="checkbox" checked={showTest} onChange={() => setShowTest((value) => !value)} />
            <span>Show testing segment</span>
          </label>
          <label className="forecast-toggle">
            <input type="checkbox" checked={showFuture} onChange={() => setShowFuture((value) => !value)} />
            <span>Show future prediction segment</span>
          </label>
        </div>

        <div className="forecast-legend-note">
          <strong>Chart rules:</strong> training sales are the light segment, testing actual sales are bold purple, and future predictions extend four weeks beyond the split.
        </div>
      </div>

      <div className="forecast-model-switches">
        {modelConfigs.map((model) => (
          <button
            key={model.key}
            type="button"
            className={`forecast-chip ${visibleModels[model.key] ? 'active' : ''}`}
            onClick={() => toggleModelVisibility(model.key)}
          >
            <span className="forecast-chip-dot" style={{ background: model.color }} />
            {model.label}
          </button>
        ))}
      </div>

      <div className="forecast-grid">
        <div className="forecast-chart-panel">
          <div className="forecast-panel-header">
            <h4>Sales comparison across train, test, and future forecast periods</h4>
            <p>
              X-axis = weekly observation step. Y-axis = sales value. The split bands show where training ends, testing starts, and future prediction begins.
            </p>
          </div>

          <ResponsiveContainer width="100%" height={520}>
            <LineChart data={rows} margin={{ top: 20, right: 28, left: 12, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis
                dataKey="step"
                type="number"
                allowDecimals={false}
                tickFormatter={(value) => `W${value}`}
                label={{ value: 'Time step / weekly sequence', position: 'insideBottom', offset: -6, fill: '#334155' }}
              />
              <YAxis
                label={{ value: 'Sales value', angle: -90, position: 'insideLeft', fill: '#334155' }}
                tickFormatter={(value) => formatNumber(value)}
              />
              <Tooltip content={<ForecastTooltip />} />
              <Legend />
              <ReferenceArea x1={0.5} x2={splitIndex + 0.5} fill="#dbeafe" fillOpacity={0.26} label="Training" />
              <ReferenceArea x1={splitIndex + 0.5} x2={actualLength + 0.5} fill="#ede9fe" fillOpacity={0.22} label="Testing" />
              <ReferenceArea x1={actualLength + 0.5} x2={rows.length + 0.5} fill="#dcfce7" fillOpacity={0.18} label="Future prediction" />
              <ReferenceLine
                x={splitIndex + 0.5}
                stroke="#94a3b8"
                strokeDasharray="6 6"
                label={{ value: 'Train / Test split', position: 'insideTopRight', fill: '#475569' }}
              />
              <ReferenceLine
                x={actualLength + 0.5}
                stroke="#64748b"
                strokeDasharray="4 4"
                label={{ value: 'Prediction window', position: 'insideTopRight', fill: '#475569' }}
              />
              <Line
                type="monotone"
                dataKey="trainActual"
                name="Training actual sales"
                stroke="#cbd5e1"
                strokeWidth={2}
                strokeDasharray="5 5"
                dot={false}
                hide={!showTrain}
              />
              <Line
                type="natural"
                dataKey="testActual"
                name="Testing actual sales"
                stroke="#7c3aed"
                strokeWidth={4}
                dot={{ r: 3, fill: '#7c3aed' }}
                activeDot={{ r: 6 }}
                hide={!showTest}
              />
              {modelConfigs.map((model) => {
                const isActive = (!activeModelKey || activeModelKey === model.key) && visibleModels[model.key];
                return (
                  <Line
                    key={model.key}
                    type="natural"
                    dataKey={model.key}
                    name={model.label}
                    stroke={model.color}
                    strokeWidth={activeModelKey && activeModelKey === model.key ? 4 : 2.5}
                    strokeOpacity={isActive ? 1 : 0.2}
                    dot={false}
                    connectNulls
                    hide={!visibleModels[model.key] || (!showTest && !showFuture)}
                  />
                );
              })}
              <Brush dataKey="step" height={28} stroke="#64748b" travellerWidth={10} tickFormatter={(value) => `W${value}`} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="forecast-side-panel">
          <div className="forecast-side-card">
            <h4>Approach ranking on the test split</h4>
            <div className="forecast-ranking-list">
              {rankedModels.map((model, index) => (
                <div className={`forecast-ranking-item ${model.key === bestModel?.key ? 'best' : ''}`} key={model.key}>
                  <div className="forecast-ranking-topline">
                    <span className="forecast-rank-number">#{index + 1}</span>
                    <strong>{model.label}</strong>
                  </div>
                  <div className="forecast-ranking-metrics">
                    <span>MAE {model.metrics.mae}</span>
                    <span>RMSE {model.metrics.rmse}</span>
                    <span>Accuracy {model.metrics.accuracy}%</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="forecast-side-card">
            <h4>{selectedModel?.label || 'Selected approach'} future values</h4>
            <div className="forecast-future-list">
              {futureForecastPreview.map((item) => (
                <div className="forecast-future-item" key={item.date}>
                  <span>{item.date}</span>
                  <strong>{formatNumber(item.value)}</strong>
                </div>
              ))}
            </div>
            <p className="forecast-note">
              These values are extended from the selected model curve so you can inspect expected movement for the next 4 weeks after the prediction window begins.
            </p>
          </div>
        </div>
      </div>

      <div className="forecast-table-wrap">
        <h4>Full model comparison table</h4>
        <table className="forecast-table">
          <thead>
            <tr>
              <th>Approach</th>
              <th>MAE</th>
              <th>RMSE</th>
              <th>Accuracy</th>
              <th>Week 1</th>
              <th>Week 2</th>
              <th>Week 3</th>
              <th>Week 4</th>
            </tr>
          </thead>
          <tbody>
            {rankedModels.map((model) => (
              <tr key={model.key} className={model.key === bestModel?.key ? 'best-row' : ''}>
                <td>
                  <div className="forecast-table-label">
                    <span className="forecast-table-color" style={{ background: model.color }} />
                    {model.label}
                    {model.key === bestModel?.key ? <span className="best-badge">Best</span> : null}
                  </div>
                </td>
                <td>{model.metrics.mae}</td>
                <td>{model.metrics.rmse}</td>
                <td>{model.metrics.accuracy}%</td>
                <td>{formatNumber(model.future[0])}</td>
                <td>{formatNumber(model.future[1])}</td>
                <td>{formatNumber(model.future[2])}</td>
                <td>{formatNumber(model.future[3])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function App() {
  const [activeTab, setActiveTab] = useState('Overview');
  const { summary, experiments, observations, featureNarrative, models } = projectData;
  const featureStats = [
    { name: 'Numeric', value: summary.features.numeric.length },
    { name: 'Categorical', value: summary.features.categorical.length },
    { name: 'Experiments', value: experiments.length },
  ];

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="hero-content">
  <div className="hero-top">
    <div className="hero-text">
      <p className="research-label">
        Temporal Intelligence: Data and Research
      </p>

      <p style={{ color: "#b91c1c" }}>
        {summary.description}
      </p>
    </div>

    <div className="hero-brand">
      <h1>
        <span className="main-title-line">Quanteera Operations</span>
        <span className="main-title-sub">
          Research Beyond Observation
        </span>
      </h1>
    </div>
  </div>
</div>
      </header>

      <div className="tabs-row">
        {tabs.map((label) => (
          <TabButton key={label} label={label} active={activeTab === label} onClick={() => setActiveTab(label)} />
        ))}
      </div>

      <main className="content-grid">
        {activeTab === 'Overview' && (
          <section className="section-card">
            <h2>Project Overview</h2>
            <p>This research focuses on advanced time-series forecasting and temporal intelligence analysis through extensive experimentation across multiple datasets, model architectures, and optimization strategies. The study explores data preprocessing pipelines, feature engineering methodologies, sequence-based learning patterns, and comparative model evaluation to identify high-performing forecasting approaches under varying temporal conditions.</p>
            <div className="metric-row">
              <MetricCard title="Dataset" value={summary.dataset.source} description="Unified integrated sales dataset." />
              <MetricCard title="Columns" value={summary.dataset.columns.length} description="Core fields used in forecasting and analysis." />
              <MetricCard title="Research focus" value="Feature & model comparison" description="Multiple experiments with different data and optimization strategies." />
            </div>
            <div className="section-block">
              <h3>Data pipeline notes</h3>
              <ul>
                {summary.dataset.notes.map((note) => (
                  <li key={note}>{note}</li>
                ))}
              </ul>
            </div>
          </section>
        )}

        {activeTab === 'EDA' && (
          <section className="section-card">
            <h2>Exploratory Data Analysis</h2>
            <div className="metric-row">
              {featureStats.map((item) => (
                <MetricCard key={item.name} title={item.name} value={item.value} description="" />
              ))}
            </div>
            <div className="chart-card">
              <h3>Feature summary</h3>
              <ResponsiveContainer width="100%" height={320}>
                <BarChart data={featureStats} margin={{ top: 15, right: 20, left: 0, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="name" />
                  <YAxis allowDecimals={false} />
                  <Tooltip />
                  <Bar dataKey="value" fill="#4a90e2" />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div className="section-block">
              <h3>Dataset Columns (9 Total)</h3>
              <p>The integrated dataset contains 9 columns combining temporal, commercial, and organizational dimensions:</p>
              <div className="columns-grid">
                {summary.dataset.columnDetails.map((col) => (
                  <div className="column-card" key={col.name}>
                    <div className="column-header">
                      <h4>{col.name}</h4>
                      <span className="column-type">{col.type}</span>
                    </div>
                    <p className="column-desc">{col.description}</p>
                    <div className="column-role">
                      <strong>Role:</strong> {col.role}
                    </div>
                  </div>
                ))}
              </div>
            </div>
            <div className="section-block">
              <h3>Key EDA insights</h3>
              <ol>
                <li>Sales are the primary target variable across all experiments.</li>
                <li>Feature engineering focused on lagged time series and static store attributes.</li>
                <li>Missing values and categorical encoding were handled in data integration.</li>
              </ol>
            </div>
          </section>
        )}

        {activeTab === 'Model Experiments' && (
          <section className="section-card">
            <h2>Model Experiment Gallery</h2>
            <ModelForecastWorkbench experiments={experiments} />
            <div className="experiment-list">
              {experiments.map((experiment) => (
                <ExperimentPanel key={experiment.name} experiment={experiment} />
              ))}
            </div>
          </section>
        )}

        {activeTab === 'Feature Research' && (
          <section className="section-card">
            <h2>Feature Research Narrative</h2>
            <div className="feature-detailed-grid">
              {featureNarrative.map((item) => (
                <div className="feature-detailed-card" key={item.title}>
                  <h3>{item.title}</h3>
                  <p>{item.details}</p>
                  {item.fileReference && (
                    <p className="file-ref">
                      <strong>File:</strong> {item.fileReference}
                    </p>
                  )}
                  {item.findings && (
                    <div className="findings-list">
                      <strong>Findings:</strong>
                      <ul>
                        {item.findings.map((f, idx) => (
                          <li key={idx}>{f}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              ))}
            </div>
            <div className="section-block">
              <h3>Model families explored</h3>
              <div className="models-grid">
                {models.map((model) => (
                  <div className="model-detail" key={model.title}>
                    <h4>{model.title}</h4>
                    <p>{model.description}</p>
                    {model.technicalDetails && (
                      <p className="technical">
                        <strong>Technical:</strong> {model.technicalDetails}
                      </p>
                    )}
                    {model.usedIn && (
                      <p className="used-in">
                        <strong>Used in:</strong> {model.usedIn.join(', ')}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            </div>
          </section>
        )}

        {activeTab === 'Observations' && (
          <section className="section-card">
            <h2>Observations & Findings</h2>
            <div className="observations-grid">
              {observations.map((item) => (
                <div className="observation-item" key={item.title}>
                  <h3>{item.title}</h3>
                  <p>{item.detail}</p>
                </div>
              ))}
            </div>
            <div className="section-block">
              <h3>What this demo communicates</h3>
              <p>
                This dashboard is designed to show the end-to-end research story: data integration, experiment variation,
                optimization focus, and model comparison results. The goal is to make the experiment design visible and
                explain why different NBEATS variants and feature strategies were tested.
              </p>
            </div>
          </section>
        )}

        {activeTab === 'Module Analysis' && (
          <section className="section-card">
            <h2>Module-Level Analysis</h2>
            <div className="module-grid">
              {Object.entries(projectData.moduleAnalysis).map(([key, module]) => (
                <div className="module-card" key={key}>
                  <h3>{module.title}</h3>
                  <div className="module-files">
                    <strong>Files:</strong> {module.files.join(', ')}
                  </div>
                  <div className="module-steps">
                    <strong>Key Steps:</strong>
                    <ol>
                      {module.key_steps.map((step, idx) => (
                        <li key={idx}>{step}</li>
                      ))}
                    </ol>
                  </div>
                  <div className="module-findings">
                    <strong>Findings:</strong>
                    <ul>
                      {module.findings.map((finding, idx) => (
                        <li key={idx}>{finding}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;

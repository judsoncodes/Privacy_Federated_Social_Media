import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'

const data = [
  { round: 1, accuracy: 62, privacy: 0.2 },
  { round: 2, accuracy: 78, privacy: 0.4 },
  { round: 3, accuracy: 91, privacy: 0.6 },
]

export default function PerformanceCharts() {
  return (
    <div className="glass rounded-2xl p-6">
      <h2 className="text-2xl font-bold mb-6">Training Performance</h2>
      
      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
            <XAxis 
              dataKey="round" 
              stroke="#94a3b8"
              label={{ value: 'Training Round', position: 'insideBottom', offset: -5, fill: '#94a3b8' }}
            />
            <YAxis 
              yAxisId="left"
              stroke="#94a3b8"
              label={{ value: 'Accuracy (%)', angle: -90, position: 'insideLeft', fill: '#94a3b8' }}
            />
            <YAxis 
              yAxisId="right"
              orientation="right"
              stroke="#94a3b8"
              label={{ value: 'Privacy Budget (ε)', angle: 90, position: 'insideRight', fill: '#94a3b8' }}
            />
            <Tooltip 
              contentStyle={{ 
                backgroundColor: 'rgba(15, 23, 42, 0.9)', 
                border: '1px solid rgba(255, 255, 255, 0.1)',
                borderRadius: '8px'
              }}
            />
            <Legend />
            <Line 
              yAxisId="left"
              type="monotone" 
              dataKey="accuracy" 
              stroke="#3b82f6" 
              strokeWidth={3}
              dot={{ fill: '#3b82f6', r: 6 }}
              name="Accuracy (%)"
            />
            <Line 
              yAxisId="right"
              type="monotone" 
              dataKey="privacy" 
              stroke="#a855f7" 
              strokeWidth={3}
              dot={{ fill: '#a855f7', r: 6 }}
              name="Privacy Budget (ε)"
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-6">
        {[
          { label: 'Final Accuracy', value: '91%', color: 'text-blue-400' },
          { label: 'Privacy Cost', value: '~1%', color: 'text-green-400' },
          { label: 'Total Rounds', value: '3', color: 'text-purple-400' },
          { label: 'Convergence', value: 'Fast', color: 'text-pink-400' },
        ].map((stat, i) => (
          <div key={i} className="glass p-3 rounded-lg text-center">
            <p className={`text-xl font-bold ${stat.color}`}>{stat.value}</p>
            <p className="text-xs text-dark-400 mt-1">{stat.label}</p>
          </div>
        ))}
      </div>
    </div>
  )
}

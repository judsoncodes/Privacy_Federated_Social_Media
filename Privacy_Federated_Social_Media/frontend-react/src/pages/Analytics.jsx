import { useState } from 'react'
import { motion } from 'framer-motion'
import { BarChart3, TrendingUp, Shield, Target, Zap, Download, Calendar, Filter } from 'lucide-react'
import { LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar, PieChart, Pie, Cell } from 'recharts'

export default function Analytics() {
  const [timeRange, setTimeRange] = useState('7d')

  // Performance over time data
  const performanceData = [
    { round: 1, accuracy: 72, loss: 0.85, privacy: 95 },
    { round: 2, accuracy: 76, loss: 0.72, privacy: 93 },
    { round: 3, accuracy: 79, loss: 0.65, privacy: 91 },
    { round: 4, accuracy: 82, loss: 0.58, privacy: 89 },
    { round: 5, accuracy: 84, loss: 0.52, privacy: 87 },
    { round: 6, accuracy: 86, loss: 0.47, privacy: 85 },
    { round: 7, accuracy: 87, loss: 0.43, privacy: 83 },
    { round: 8, accuracy: 88, loss: 0.40, privacy: 81 }
  ]

  // Sentiment distribution
  const sentimentData = [
    { name: 'Positive', value: 328, color: '#10b981' },
    { name: 'Negative', value: 244, color: '#ef4444' },
    { name: 'Neutral', value: 160, color: '#f59e0b' }
  ]

  // Model comparison
  const modelComparison = [
    { metric: 'Accuracy', federated: 88, centralized: 91, local: 75 },
    { metric: 'Precision', federated: 86, centralized: 89, local: 73 },
    { metric: 'Recall', federated: 87, centralized: 90, local: 74 },
    { metric: 'F1-Score', federated: 86.5, centralized: 89.5, local: 73.5 },
    { metric: 'Privacy', federated: 95, centralized: 0, local: 100 }
  ]

  // Privacy metrics over rounds
  const privacyData = [
    { round: 1, epsilon: 0.25, delta: 1e-5, noise: 0.15 },
    { round: 2, epsilon: 0.50, delta: 1e-5, noise: 0.18 },
    { round: 3, epsilon: 0.75, delta: 1e-5, noise: 0.21 },
    { round: 4, epsilon: 1.00, delta: 1e-5, noise: 0.24 },
    { round: 5, epsilon: 1.25, delta: 1e-5, noise: 0.27 },
    { round: 6, epsilon: 1.50, delta: 1e-5, noise: 0.30 },
    { round: 7, epsilon: 1.75, delta: 1e-5, noise: 0.33 },
    { round: 8, epsilon: 2.00, delta: 1e-5, noise: 0.36 }
  ]

  // Client contribution
  const clientContribution = [
    { client: 'Client 1', samples: 366, accuracy: 87.5, rounds: 8 },
    { client: 'Client 2', samples: 366, accuracy: 85.2, rounds: 8 }
  ]

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="space-y-6"
    >
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold mb-2">Advanced Analytics</h1>
          <p className="text-dark-400">Deep insights into model performance and privacy metrics</p>
        </div>
        <div className="flex gap-3">
          <select
            value={timeRange}
            onChange={(e) => setTimeRange(e.target.value)}
            className="px-4 py-2 glass rounded-xl focus:outline-none focus:ring-2 focus:ring-blue-500/50"
          >
            <option value="24h">Last 24 Hours</option>
            <option value="7d">Last 7 Days</option>
            <option value="30d">Last 30 Days</option>
            <option value="all">All Time</option>
          </select>
          <motion.button
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.95 }}
            className="px-4 py-2 glass rounded-xl font-semibold flex items-center gap-2 hover:bg-dark-700 transition-all"
          >
            <Download className="w-4 h-4" />
            Export
          </motion.button>
        </div>
      </div>

      {/* Key Metrics */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <div className="glass rounded-xl p-6">
          <Target className="w-8 h-8 text-green-400 mb-2" />
          <div className="text-3xl font-bold mb-1">88.2%</div>
          <div className="text-sm text-dark-400">Model Accuracy</div>
          <div className="text-xs text-green-400 mt-2">↑ 2.3% from last round</div>
        </div>

        <div className="glass rounded-xl p-6">
          <Shield className="w-8 h-8 text-purple-400 mb-2" />
          <div className="text-3xl font-bold mb-1">ε = 2.0</div>
          <div className="text-sm text-dark-400">Privacy Budget</div>
          <div className="text-xs text-purple-400 mt-2">δ = 1×10⁻⁵</div>
        </div>

        <div className="glass rounded-xl p-6">
          <Zap className="w-8 h-8 text-yellow-400 mb-2" />
          <div className="text-3xl font-bold mb-1">8</div>
          <div className="text-sm text-dark-400">Training Rounds</div>
          <div className="text-xs text-yellow-400 mt-2">Completed successfully</div>
        </div>

        <div className="glass rounded-xl p-6">
          <TrendingUp className="w-8 h-8 text-blue-400 mb-2" />
          <div className="text-3xl font-bold mb-1">732</div>
          <div className="text-sm text-dark-400">Total Samples</div>
          <div className="text-xs text-blue-400 mt-2">Across 2 clients</div>
        </div>
      </div>

      {/* Performance Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Accuracy & Loss Over Time */}
        <div className="glass rounded-2xl p-6">
          <h2 className="text-xl font-bold mb-6">Performance Over Rounds</h2>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={performanceData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
              <XAxis dataKey="round" stroke="#9ca3af" />
              <YAxis stroke="#9ca3af" />
              <Tooltip 
                contentStyle={{ backgroundColor: '#1f2937', border: '1px solid #374151', borderRadius: '8px' }}
              />
              <Legend />
              <Line type="monotone" dataKey="accuracy" stroke="#10b981" strokeWidth={2} name="Accuracy %" />
              <Line type="monotone" dataKey="loss" stroke="#ef4444" strokeWidth={2} name="Loss" />
            </LineChart>
          </ResponsiveContainer>
        </div>

        {/* Sentiment Distribution */}
        <div className="glass rounded-2xl p-6">
          <h2 className="text-xl font-bold mb-6">Sentiment Distribution</h2>
          <ResponsiveContainer width="100%" height={300}>
            <PieChart>
              <Pie
                data={sentimentData}
                cx="50%"
                cy="50%"
                labelLine={false}
                label={({ name, percent }) => `${name} ${(percent * 100).toFixed(0)}%`}
                outerRadius={100}
                fill="#8884d8"
                dataKey="value"
              >
                {sentimentData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={entry.color} />
                ))}
              </Pie>
              <Tooltip 
                contentStyle={{ backgroundColor: '#1f2937', border: '1px solid #374151', borderRadius: '8px' }}
              />
            </PieChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Model Comparison */}
      <div className="glass rounded-2xl p-6">
        <h2 className="text-xl font-bold mb-6">Model Comparison: Federated vs Centralized vs Local</h2>
        <ResponsiveContainer width="100%" height={350}>
          <RadarChart data={modelComparison}>
            <PolarGrid stroke="#374151" />
            <PolarAngleAxis dataKey="metric" stroke="#9ca3af" />
            <PolarRadiusAxis stroke="#9ca3af" />
            <Radar name="Federated" dataKey="federated" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.6} />
            <Radar name="Centralized" dataKey="centralized" stroke="#10b981" fill="#10b981" fillOpacity={0.6} />
            <Radar name="Local" dataKey="local" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.6} />
            <Legend />
            <Tooltip 
              contentStyle={{ backgroundColor: '#1f2937', border: '1px solid #374151', borderRadius: '8px' }}
            />
          </RadarChart>
        </ResponsiveContainer>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Privacy Budget Consumption */}
        <div className="glass rounded-2xl p-6">
          <h2 className="text-xl font-bold mb-6">Privacy Budget Consumption</h2>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={privacyData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
              <XAxis dataKey="round" stroke="#9ca3af" />
              <YAxis stroke="#9ca3af" />
              <Tooltip 
                contentStyle={{ backgroundColor: '#1f2937', border: '1px solid #374151', borderRadius: '8px' }}
              />
              <Legend />
              <Line type="monotone" dataKey="epsilon" stroke="#a855f7" strokeWidth={2} name="Epsilon (ε)" />
              <Line type="monotone" dataKey="noise" stroke="#ec4899" strokeWidth={2} name="Noise Level" />
            </LineChart>
          </ResponsiveContainer>
        </div>

        {/* Client Contribution */}
        <div className="glass rounded-2xl p-6">
          <h2 className="text-xl font-bold mb-6">Client Contribution</h2>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={clientContribution}>
              <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
              <XAxis dataKey="client" stroke="#9ca3af" />
              <YAxis stroke="#9ca3af" />
              <Tooltip 
                contentStyle={{ backgroundColor: '#1f2937', border: '1px solid #374151', borderRadius: '8px' }}
              />
              <Legend />
              <Bar dataKey="samples" fill="#3b82f6" name="Samples" />
              <Bar dataKey="accuracy" fill="#10b981" name="Accuracy %" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Detailed Metrics Table */}
      <div className="glass rounded-2xl p-6">
        <h2 className="text-xl font-bold mb-6">Detailed Performance Metrics</h2>
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead>
              <tr className="border-b border-dark-700">
                <th className="text-left py-3 px-4 text-sm font-semibold text-dark-400">Round</th>
                <th className="text-left py-3 px-4 text-sm font-semibold text-dark-400">Accuracy</th>
                <th className="text-left py-3 px-4 text-sm font-semibold text-dark-400">Loss</th>
                <th className="text-left py-3 px-4 text-sm font-semibold text-dark-400">Epsilon (ε)</th>
                <th className="text-left py-3 px-4 text-sm font-semibold text-dark-400">Privacy Score</th>
                <th className="text-left py-3 px-4 text-sm font-semibold text-dark-400">Status</th>
              </tr>
            </thead>
            <tbody>
              {performanceData.map((row, i) => (
                <motion.tr
                  key={i}
                  initial={{ opacity: 0, x: -20 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: i * 0.05 }}
                  className="border-b border-dark-800 hover:bg-dark-800/50 transition-colors"
                >
                  <td className="py-3 px-4 font-semibold">Round {row.round}</td>
                  <td className="py-3 px-4">
                    <span className="text-green-400 font-semibold">{row.accuracy}%</span>
                  </td>
                  <td className="py-3 px-4">
                    <span className="text-red-400 font-semibold">{row.loss.toFixed(2)}</span>
                  </td>
                  <td className="py-3 px-4">
                    <span className="text-purple-400 font-semibold">{privacyData[i].epsilon.toFixed(2)}</span>
                  </td>
                  <td className="py-3 px-4">
                    <div className="flex items-center gap-2">
                      <div className="flex-1 h-2 bg-dark-700 rounded-full overflow-hidden">
                        <div 
                          className="h-full bg-gradient-to-r from-purple-500 to-pink-500"
                          style={{ width: `${row.privacy}%` }}
                        />
                      </div>
                      <span className="text-sm font-semibold">{row.privacy}%</span>
                    </div>
                  </td>
                  <td className="py-3 px-4">
                    <span className="px-2 py-1 bg-green-500/20 text-green-400 rounded-full text-xs font-semibold">
                      Completed
                    </span>
                  </td>
                </motion.tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Privacy-Utility Trade-off */}
      <div className="glass rounded-2xl p-6">
        <h2 className="text-xl font-bold mb-4">Privacy-Utility Trade-off Analysis</h2>
        <p className="text-sm text-dark-400 mb-6">
          Understanding the balance between data privacy and model performance
        </p>
        
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="p-4 glass rounded-xl border border-green-500/30">
            <div className="text-sm text-dark-400 mb-2">Strong Privacy (ε = 0.5)</div>
            <div className="text-2xl font-bold text-green-400 mb-1">95%</div>
            <div className="text-xs text-dark-500">Privacy Score</div>
            <div className="text-sm text-dark-300 mt-2">Accuracy: ~82%</div>
          </div>

          <div className="p-4 glass rounded-xl border border-blue-500/30">
            <div className="text-sm text-dark-400 mb-2">Balanced (ε = 2.0)</div>
            <div className="text-2xl font-bold text-blue-400 mb-1">81%</div>
            <div className="text-xs text-dark-500">Privacy Score</div>
            <div className="text-sm text-dark-300 mt-2">Accuracy: ~88%</div>
          </div>

          <div className="p-4 glass rounded-xl border border-yellow-500/30">
            <div className="text-sm text-dark-400 mb-2">Weak Privacy (ε = 5.0)</div>
            <div className="text-2xl font-bold text-yellow-400 mb-1">65%</div>
            <div className="text-xs text-dark-500">Privacy Score</div>
            <div className="text-sm text-dark-300 mt-2">Accuracy: ~91%</div>
          </div>
        </div>
      </div>
    </motion.div>
  )
}

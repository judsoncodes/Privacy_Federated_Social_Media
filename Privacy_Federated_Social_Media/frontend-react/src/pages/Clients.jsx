import { useState } from 'react'
import { motion } from 'framer-motion'
import { Users, Smartphone, Activity, Database, Shield, TrendingUp, MapPin, Wifi } from 'lucide-react'

export default function Clients() {
  const [clients] = useState([
    {
      id: 1,
      name: 'Client 1',
      status: 'active',
      location: 'North America',
      samples: 366,
      accuracy: 87.5,
      lastUpdate: '2 min ago',
      dataDistribution: { positive: 45, negative: 30, neutral: 25 },
      rounds: 8,
      avgLatency: 120
    },
    {
      id: 2,
      name: 'Client 2',
      status: 'active',
      location: 'Europe',
      samples: 366,
      accuracy: 85.2,
      lastUpdate: '3 min ago',
      dataDistribution: { positive: 40, negative: 35, neutral: 25 },
      rounds: 8,
      avgLatency: 145
    }
  ])

  const totalSamples = clients.reduce((sum, c) => sum + c.samples, 0)
  const avgAccuracy = (clients.reduce((sum, c) => sum + c.accuracy, 0) / clients.length).toFixed(1)
  const activeClients = clients.filter(c => c.status === 'active').length

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="space-y-6"
    >
      {/* Header */}
      <div>
        <h1 className="text-3xl font-bold mb-2">Client Management</h1>
        <p className="text-dark-400">Monitor and manage federated learning participants</p>
      </div>

      {/* Overview Stats */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <div className="glass rounded-xl p-6">
          <div className="flex items-center justify-between mb-2">
            <Users className="w-8 h-8 text-blue-400" />
            <div className="text-xs px-2 py-1 bg-green-500/20 text-green-400 rounded-full">
              {activeClients} Active
            </div>
          </div>
          <div className="text-3xl font-bold mb-1">{clients.length}</div>
          <div className="text-sm text-dark-400">Total Clients</div>
        </div>

        <div className="glass rounded-xl p-6">
          <Database className="w-8 h-8 text-green-400 mb-2" />
          <div className="text-3xl font-bold mb-1">{totalSamples}</div>
          <div className="text-sm text-dark-400">Total Samples</div>
        </div>

        <div className="glass rounded-xl p-6">
          <TrendingUp className="w-8 h-8 text-purple-400 mb-2" />
          <div className="text-3xl font-bold mb-1">{avgAccuracy}%</div>
          <div className="text-sm text-dark-400">Avg Accuracy</div>
        </div>

        <div className="glass rounded-xl p-6">
          <Shield className="w-8 h-8 text-pink-400 mb-2" />
          <div className="text-3xl font-bold mb-1">100%</div>
          <div className="text-sm text-dark-400">Privacy Compliant</div>
        </div>
      </div>

      {/* Client Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {clients.map((client, i) => (
          <motion.div
            key={client.id}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.1 }}
            className="glass rounded-2xl p-6 hover:shadow-lg hover:shadow-blue-500/10 transition-all"
          >
            {/* Client Header */}
            <div className="flex items-start justify-between mb-6">
              <div className="flex items-center gap-3">
                <div className="w-12 h-12 rounded-xl bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center">
                  <Smartphone className="w-6 h-6" />
                </div>
                <div>
                  <h3 className="text-xl font-bold">{client.name}</h3>
                  <div className="flex items-center gap-2 text-sm text-dark-400">
                    <MapPin className="w-3 h-3" />
                    {client.location}
                  </div>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <div className={`w-2 h-2 rounded-full ${client.status === 'active' ? 'bg-green-500 animate-pulse' : 'bg-gray-500'}`} />
                <span className="text-xs text-dark-400 capitalize">{client.status}</span>
              </div>
            </div>

            {/* Stats Grid */}
            <div className="grid grid-cols-3 gap-4 mb-6">
              <div className="text-center p-3 glass rounded-lg">
                <Database className="w-4 h-4 text-blue-400 mx-auto mb-1" />
                <div className="text-lg font-bold">{client.samples}</div>
                <div className="text-xs text-dark-400">Samples</div>
              </div>
              <div className="text-center p-3 glass rounded-lg">
                <Activity className="w-4 h-4 text-green-400 mx-auto mb-1" />
                <div className="text-lg font-bold">{client.accuracy}%</div>
                <div className="text-xs text-dark-400">Accuracy</div>
              </div>
              <div className="text-center p-3 glass rounded-lg">
                <Wifi className="w-4 h-4 text-purple-400 mx-auto mb-1" />
                <div className="text-lg font-bold">{client.avgLatency}ms</div>
                <div className="text-xs text-dark-400">Latency</div>
              </div>
            </div>

            {/* Data Distribution */}
            <div className="mb-4">
              <div className="flex justify-between text-sm mb-2">
                <span className="text-dark-400">Data Distribution</span>
                <span className="text-xs text-dark-500">{client.samples} samples</span>
              </div>
              <div className="flex h-2 rounded-full overflow-hidden">
                <div 
                  className="bg-green-500" 
                  style={{ width: `${client.dataDistribution.positive}%` }}
                  title={`Positive: ${client.dataDistribution.positive}%`}
                />
                <div 
                  className="bg-red-500" 
                  style={{ width: `${client.dataDistribution.negative}%` }}
                  title={`Negative: ${client.dataDistribution.negative}%`}
                />
                <div 
                  className="bg-yellow-500" 
                  style={{ width: `${client.dataDistribution.neutral}%` }}
                  title={`Neutral: ${client.dataDistribution.neutral}%`}
                />
              </div>
              <div className="flex justify-between text-xs text-dark-500 mt-2">
                <span>😊 {client.dataDistribution.positive}%</span>
                <span>😞 {client.dataDistribution.negative}%</span>
                <span>😐 {client.dataDistribution.neutral}%</span>
              </div>
            </div>

            {/* Footer */}
            <div className="flex items-center justify-between pt-4 border-t border-dark-700">
              <div className="text-sm">
                <span className="text-dark-400">Last update: </span>
                <span className="text-dark-200">{client.lastUpdate}</span>
              </div>
              <div className="text-sm">
                <span className="text-dark-400">Rounds: </span>
                <span className="font-bold text-blue-400">{client.rounds}</span>
              </div>
            </div>
          </motion.div>
        ))}
      </div>

      {/* Network Topology */}
      <div className="glass rounded-2xl p-6">
        <h2 className="text-xl font-bold mb-6">Network Topology</h2>
        
        <div className="relative h-64 flex items-center justify-center">
          {/* Central Server */}
          <motion.div
            initial={{ scale: 0 }}
            animate={{ scale: 1 }}
            className="absolute w-24 h-24 rounded-2xl bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center shadow-lg shadow-blue-500/50"
          >
            <Database className="w-12 h-12" />
          </motion.div>

          {/* Client Nodes */}
          {clients.map((client, i) => {
            const angle = (i * 360) / clients.length
            const radius = 120
            const x = Math.cos((angle * Math.PI) / 180) * radius
            const y = Math.sin((angle * Math.PI) / 180) * radius

            return (
              <motion.div
                key={client.id}
                initial={{ scale: 0, x: 0, y: 0 }}
                animate={{ scale: 1, x, y }}
                transition={{ delay: i * 0.2 }}
                className="absolute"
              >
                {/* Connection Line */}
                <svg className="absolute inset-0 w-full h-full pointer-events-none" style={{ left: -x, top: -y }}>
                  <motion.line
                    x1="50%"
                    y1="50%"
                    x2={`calc(50% + ${x}px)`}
                    y2={`calc(50% + ${y}px)`}
                    stroke="rgba(59, 130, 246, 0.3)"
                    strokeWidth="2"
                    strokeDasharray="5,5"
                    initial={{ pathLength: 0 }}
                    animate={{ pathLength: 1 }}
                    transition={{ duration: 1, delay: i * 0.2 }}
                  />
                </svg>

                {/* Client Node */}
                <div className="w-16 h-16 rounded-xl glass border-2 border-blue-500/30 flex items-center justify-center relative">
                  <Smartphone className="w-8 h-8 text-blue-400" />
                  <div className={`absolute -top-1 -right-1 w-3 h-3 rounded-full ${client.status === 'active' ? 'bg-green-500 animate-pulse' : 'bg-gray-500'}`} />
                </div>
                <div className="text-xs text-center mt-2 font-semibold">{client.name}</div>
              </motion.div>
            )
          })}
        </div>

        <div className="text-center text-sm text-dark-400 mt-6">
          Federated architecture with {clients.length} distributed clients
        </div>
      </div>
    </motion.div>
  )
}

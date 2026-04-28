import { motion } from 'framer-motion'
import { Server, Smartphone, ArrowRight } from 'lucide-react'

export default function FederatedNetwork() {
  return (
    <div className="glass rounded-2xl p-6">
      <h2 className="text-2xl font-bold mb-6">Federated Network</h2>
      
      <div className="flex items-center justify-center gap-8 py-8">
        {/* Client 1 */}
        <motion.div
          initial={{ opacity: 0, x: -50 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ delay: 0.2 }}
          className="flex flex-col items-center"
        >
          <div className="w-20 h-20 rounded-2xl bg-gradient-to-br from-purple-500 to-pink-500 flex items-center justify-center mb-3 animate-pulse-slow">
            <Smartphone className="w-10 h-10 text-white" />
          </div>
          <p className="text-sm font-semibold">Client 1</p>
          <p className="text-xs text-dark-400">Local Data</p>
        </motion.div>

        {/* Arrow */}
        <motion.div
          initial={{ opacity: 0, scale: 0 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ delay: 0.4 }}
        >
          <ArrowRight className="w-8 h-8 text-blue-400" />
        </motion.div>

        {/* Server */}
        <motion.div
          initial={{ opacity: 0, scale: 0.8 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ delay: 0.6 }}
          className="flex flex-col items-center"
        >
          <div className="w-24 h-24 rounded-2xl bg-gradient-to-br from-blue-500 to-cyan-500 flex items-center justify-center mb-3 glow-border">
            <Server className="w-12 h-12 text-white" />
          </div>
          <p className="text-sm font-semibold">Central Server</p>
          <p className="text-xs text-dark-400">Aggregates Updates</p>
        </motion.div>

        {/* Arrow */}
        <motion.div
          initial={{ opacity: 0, scale: 0 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ delay: 0.8 }}
        >
          <ArrowRight className="w-8 h-8 text-blue-400 transform rotate-180" />
        </motion.div>

        {/* Client 2 */}
        <motion.div
          initial={{ opacity: 0, x: 50 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ delay: 1 }}
          className="flex flex-col items-center"
        >
          <div className="w-20 h-20 rounded-2xl bg-gradient-to-br from-orange-500 to-red-500 flex items-center justify-center mb-3 animate-pulse-slow" style={{ animationDelay: '1s' }}>
            <Smartphone className="w-10 h-10 text-white" />
          </div>
          <p className="text-sm font-semibold">Client 2</p>
          <p className="text-xs text-dark-400">Local Data</p>
        </motion.div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-6">
        {[
          { label: 'Data Privacy', value: '100%', desc: 'Raw data never leaves devices' },
          { label: 'Model Updates', value: 'Encrypted', desc: 'Only gradients shared' },
          { label: 'Clients Active', value: '2/2', desc: 'All clients participating' },
        ].map((stat, i) => (
          <motion.div
            key={i}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 1.2 + i * 0.1 }}
            className="glass p-4 rounded-xl text-center"
          >
            <p className="text-2xl font-bold text-blue-400 mb-1">{stat.value}</p>
            <p className="text-sm font-semibold mb-1">{stat.label}</p>
            <p className="text-xs text-dark-400">{stat.desc}</p>
          </motion.div>
        ))}
      </div>
    </div>
  )
}

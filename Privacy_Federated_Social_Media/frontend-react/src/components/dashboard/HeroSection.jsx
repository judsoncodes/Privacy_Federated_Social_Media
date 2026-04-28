import { motion } from 'framer-motion'
import { Shield, Zap, Lock, TrendingUp } from 'lucide-react'

export default function HeroSection() {
  return (
    <div className="relative overflow-hidden rounded-2xl glass p-8 md:p-12">
      {/* Animated background */}
      <div className="absolute inset-0 opacity-30">
        <div className="absolute top-0 -left-4 w-72 h-72 bg-purple-500 rounded-full mix-blend-multiply filter blur-xl animate-float" />
        <div className="absolute top-0 -right-4 w-72 h-72 bg-blue-500 rounded-full mix-blend-multiply filter blur-xl animate-float" style={{ animationDelay: '2s' }} />
        <div className="absolute -bottom-8 left-20 w-72 h-72 bg-pink-500 rounded-full mix-blend-multiply filter blur-xl animate-float" style={{ animationDelay: '4s' }} />
      </div>

      <div className="relative z-10">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
        >
          <div className="inline-flex items-center gap-2 px-4 py-2 glass rounded-full mb-6">
            <Shield className="w-4 h-4 text-green-400" />
            <span className="text-sm font-medium text-green-400">Privacy-Preserving AI</span>
          </div>

          <h1 className="text-4xl md:text-6xl font-bold mb-4">
            <span className="gradient-text">
              Privacy-Preserving AI
            </span>
            <br />
            <span className="text-white">
              Sentiment Intelligence
            </span>
          </h1>

          <p className="text-lg text-dark-300 mb-8 max-w-2xl">
            Harness the power of federated learning with differential privacy. 
            Train AI models collaboratively without compromising data security.
          </p>

          <div className="flex flex-wrap gap-4">
            <motion.button
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
              className="px-6 py-3 bg-gradient-to-r from-blue-500 to-purple-600 rounded-xl font-semibold hover:shadow-lg hover:shadow-blue-500/50 transition-all"
            >
              Start Analysis
            </motion.button>
            <motion.button
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
              className="px-6 py-3 glass rounded-xl font-semibold hover:bg-white/10 transition-all"
            >
              View Documentation
            </motion.button>
          </div>
        </motion.div>

        {/* Stats */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-12">
          {[
            { icon: Shield, label: 'Privacy Level', value: 'Strong', color: 'text-green-400' },
            { icon: Zap, label: 'Accuracy', value: '97.5%', color: 'text-blue-400' },
            { icon: Lock, label: 'Epsilon', value: '0.6', color: 'text-purple-400' },
            { icon: TrendingUp, label: 'Clients', value: '2', color: 'text-pink-400' },
          ].map((stat, i) => (
            <motion.div
              key={i}
              initial={{ opacity: 0, scale: 0.9 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ delay: 0.2 + i * 0.1 }}
              className="glass p-4 rounded-xl"
            >
              <stat.icon className={`w-5 h-5 ${stat.color} mb-2`} />
              <p className="text-2xl font-bold">{stat.value}</p>
              <p className="text-sm text-dark-400">{stat.label}</p>
            </motion.div>
          ))}
        </div>
      </div>
    </div>
  )
}

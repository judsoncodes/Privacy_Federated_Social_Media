import { motion } from 'framer-motion'
import { Shield, Lock, Eye, CheckCircle } from 'lucide-react'

export default function PrivacyMetrics() {
  return (
    <div className="glass rounded-2xl p-6 h-full">
      <div className="flex items-center gap-2 mb-6">
        <Shield className="w-6 h-6 text-green-400" />
        <h2 className="text-xl font-bold">Privacy Metrics</h2>
      </div>

      <div className="space-y-6">
        {/* Privacy Gauge */}
        <div className="text-center">
          <div className="relative w-40 h-40 mx-auto mb-4">
            <svg className="w-full h-full transform -rotate-90">
              <circle
                cx="80"
                cy="80"
                r="70"
                stroke="currentColor"
                strokeWidth="12"
                fill="none"
                className="text-dark-800"
              />
              <motion.circle
                cx="80"
                cy="80"
                r="70"
                stroke="url(#gradient)"
                strokeWidth="12"
                fill="none"
                strokeLinecap="round"
                initial={{ strokeDasharray: "0 440" }}
                animate={{ strokeDasharray: "176 440" }}
                transition={{ duration: 2, ease: "easeOut" }}
              />
              <defs>
                <linearGradient id="gradient" x1="0%" y1="0%" x2="100%" y2="0%">
                  <stop offset="0%" stopColor="#10b981" />
                  <stop offset="100%" stopColor="#3b82f6" />
                </linearGradient>
              </defs>
            </svg>
            <div className="absolute inset-0 flex flex-col items-center justify-center">
              <p className="text-3xl font-bold text-green-400">ε = 0.6</p>
              <p className="text-xs text-dark-400">Strong Privacy</p>
            </div>
          </div>
        </div>

        {/* Metrics */}
        <div className="space-y-3">
          {[
            { label: 'Epsilon (ε)', value: '0.6', icon: Lock, color: 'text-green-400' },
            { label: 'Delta (δ)', value: '1e-5', icon: Eye, color: 'text-blue-400' },
            { label: 'Privacy Level', value: 'Strong', icon: Shield, color: 'text-purple-400' },
            { label: 'DP Mechanism', value: 'DP-SGD', icon: CheckCircle, color: 'text-pink-400' },
          ].map((metric, i) => (
            <motion.div
              key={i}
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: i * 0.1 }}
              className="flex items-center justify-between p-3 glass rounded-lg"
            >
              <div className="flex items-center gap-3">
                <metric.icon className={`w-5 h-5 ${metric.color}`} />
                <span className="text-sm text-dark-300">{metric.label}</span>
              </div>
              <span className="font-bold font-mono">{metric.value}</span>
            </motion.div>
          ))}
        </div>

        {/* Privacy Badge */}
        <div className="p-4 bg-gradient-to-br from-green-500/10 to-emerald-500/10 border border-green-500/30 rounded-xl">
          <p className="text-sm text-green-400 font-semibold mb-1">✓ Privacy Guaranteed</p>
          <p className="text-xs text-dark-400">
            Mathematical proof that individual data cannot be reconstructed from the model.
          </p>
        </div>
      </div>
    </div>
  )
}

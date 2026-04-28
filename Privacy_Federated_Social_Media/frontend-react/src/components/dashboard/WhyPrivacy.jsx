import { Shield, Lock, Eye, Database } from 'lucide-react'
import { motion } from 'framer-motion'

const features = [
  { icon: Shield, title: 'Differential Privacy', desc: 'Mathematical guarantees protect individual data' },
  { icon: Lock, title: 'Encrypted Updates', desc: 'Only model gradients are shared, never raw data' },
  { icon: Eye, title: 'No Data Leakage', desc: 'Impossible to reconstruct training samples' },
  { icon: Database, title: 'Local Storage', desc: 'All sensitive data stays on client devices' },
]

export default function WhyPrivacy() {
  return (
    <div className="glass rounded-2xl p-6">
      <h2 className="text-2xl font-bold mb-6">Why Privacy Matters</h2>
      
      <div className="space-y-4">
        {features.map((feature, i) => (
          <motion.div
            key={i}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.1 }}
            className="flex items-start gap-4 p-4 glass rounded-xl hover:bg-white/10 transition-all"
          >
            <div className="p-3 bg-gradient-to-br from-blue-500/20 to-purple-500/20 rounded-lg">
              <feature.icon className="w-6 h-6 text-blue-400" />
            </div>
            <div>
              <h3 className="font-semibold mb-1">{feature.title}</h3>
              <p className="text-sm text-dark-400">{feature.desc}</p>
            </div>
          </motion.div>
        ))}
      </div>

      <div className="mt-6 p-4 bg-gradient-to-br from-green-500/10 to-emerald-500/10 border border-green-500/30 rounded-xl">
        <p className="text-sm font-semibold text-green-400 mb-2">
          🔒 GDPR & HIPAA Compliant
        </p>
        <p className="text-xs text-dark-400">
          Our privacy-preserving approach meets the strictest data protection regulations worldwide.
        </p>
      </div>
    </div>
  )
}

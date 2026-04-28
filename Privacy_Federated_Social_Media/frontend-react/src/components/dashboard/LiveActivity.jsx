import { motion } from 'framer-motion'
import { Activity, CheckCircle, Zap, Users } from 'lucide-react'

const activities = [
  { icon: Zap, text: 'Client 1 completed training', time: '2s ago', color: 'text-blue-400' },
  { icon: Users, text: 'Client 2 completed training', time: '3s ago', color: 'text-purple-400' },
  { icon: CheckCircle, text: 'Model aggregation successful', time: '5s ago', color: 'text-green-400' },
  { icon: Activity, text: 'Round 3 completed', time: '6s ago', color: 'text-pink-400' },
]

export default function LiveActivity() {
  return (
    <div className="glass rounded-2xl p-6">
      <div className="flex items-center gap-2 mb-6">
        <Activity className="w-6 h-6 text-blue-400" />
        <h2 className="text-xl font-bold">Live Activity</h2>
        <div className="ml-auto w-2 h-2 rounded-full bg-green-400 animate-pulse" />
      </div>

      <div className="space-y-3">
        {activities.map((activity, i) => (
          <motion.div
            key={i}
            initial={{ opacity: 0, x: -20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: i * 0.1 }}
            className="flex items-start gap-3 p-3 glass rounded-lg hover:bg-white/10 transition-all cursor-pointer"
          >
            <div className={`p-2 glass rounded-lg ${activity.color}`}>
              <activity.icon className="w-4 h-4" />
            </div>
            <div className="flex-1">
              <p className="text-sm font-medium">{activity.text}</p>
              <p className="text-xs text-dark-400 mt-1">{activity.time}</p>
            </div>
          </motion.div>
        ))}
      </div>

      <button className="w-full mt-4 px-4 py-2 glass rounded-lg text-sm font-medium hover:bg-white/10 transition-all">
        View All Activity
      </button>
    </div>
  )
}

import { motion } from 'framer-motion'
import HeroSection from '../components/dashboard/HeroSection'
import SentimentPredictor from '../components/dashboard/SentimentPredictor'
import PrivacyMetrics from '../components/dashboard/PrivacyMetrics'
import FederatedNetwork from '../components/dashboard/FederatedNetwork'
import PerformanceCharts from '../components/dashboard/PerformanceCharts'
import LiveActivity from '../components/dashboard/LiveActivity'
import WhyPrivacy from '../components/dashboard/WhyPrivacy'

const container = {
  hidden: { opacity: 0 },
  show: {
    opacity: 1,
    transition: {
      staggerChildren: 0.1
    }
  }
}

const item = {
  hidden: { opacity: 0, y: 20 },
  show: { opacity: 1, y: 0 }
}

export default function Dashboard() {
  return (
    <motion.div
      variants={container}
      initial="hidden"
      animate="show"
      className="space-y-8"
    >
      <motion.div variants={item}>
        <HeroSection />
      </motion.div>

      <motion.div variants={item}>
        <SentimentPredictor />
      </motion.div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <motion.div variants={item} className="lg:col-span-2">
          <PerformanceCharts />
        </motion.div>
        <motion.div variants={item}>
          <PrivacyMetrics />
        </motion.div>
      </div>

      <motion.div variants={item}>
        <FederatedNetwork />
      </motion.div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <motion.div variants={item}>
          <LiveActivity />
        </motion.div>
        <motion.div variants={item}>
          <WhyPrivacy />
        </motion.div>
      </div>
    </motion.div>
  )
}

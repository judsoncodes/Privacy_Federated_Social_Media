import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Play, Pause, RotateCcw, Settings, Zap, Clock, Database, Shield, CheckCircle, AlertCircle } from 'lucide-react'
import toast from 'react-hot-toast'

export default function Training() {
  const [isTraining, setIsTraining] = useState(false)
  const [currentRound, setCurrentRound] = useState(0)
  const [config, setConfig] = useState({
    rounds: 10,
    localEpochs: 5,
    batchSize: 32,
    learningRate: 0.001,
    epsilon: 2.0,
    delta: 1e-5,
    clipNorm: 1.0
  })
  const [logs, setLogs] = useState([
    { time: '10:23:45', type: 'info', message: 'System initialized' },
    { time: '10:23:46', type: 'success', message: 'Model loaded successfully' }
  ])

  const startTraining = () => {
    setIsTraining(true)
    toast.success('Training started!')
    
    // Simulate training progress
    let round = 0
    const interval = setInterval(() => {
      round++
      setCurrentRound(round)
      setLogs(prev => [...prev, {
        time: new Date().toLocaleTimeString(),
        type: 'info',
        message: `Round ${round}/${config.rounds} - Aggregating client updates`
      }])
      
      if (round >= config.rounds) {
        clearInterval(interval)
        setIsTraining(false)
        toast.success('Training completed!')
        setLogs(prev => [...prev, {
          time: new Date().toLocaleTimeString(),
          type: 'success',
          message: 'Training completed successfully'
        }])
      }
    }, 2000)
  }

  const pauseTraining = () => {
    setIsTraining(false)
    toast('Training paused', { icon: '⏸️' })
  }

  const resetTraining = () => {
    setIsTraining(false)
    setCurrentRound(0)
    setLogs([{ time: new Date().toLocaleTimeString(), type: 'info', message: 'System reset' }])
    toast.success('Training reset')
  }

  const progress = (currentRound / config.rounds) * 100

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="space-y-6"
    >
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold mb-2">Training Control Center</h1>
          <p className="text-dark-400">Configure and monitor federated learning sessions</p>
        </div>
        <div className="flex gap-3">
          <motion.button
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.95 }}
            onClick={resetTraining}
            disabled={isTraining}
            className="px-4 py-2 glass rounded-xl font-semibold flex items-center gap-2 hover:bg-dark-700 transition-all disabled:opacity-50"
          >
            <RotateCcw className="w-4 h-4" />
            Reset
          </motion.button>
          <motion.button
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.95 }}
            onClick={isTraining ? pauseTraining : startTraining}
            className="px-6 py-3 bg-gradient-to-r from-blue-500 to-purple-600 rounded-xl font-semibold flex items-center gap-2"
          >
            {isTraining ? (
              <>
                <Pause className="w-5 h-5" />
                Pause
              </>
            ) : (
              <>
                <Play className="w-5 h-5" />
                Start Training
              </>
            )}
          </motion.button>
        </div>
      </div>

      {/* Training Progress */}
      <div className="glass rounded-2xl p-6">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-xl font-bold">Training Progress</h2>
          <div className="flex items-center gap-2">
            <div className={`w-2 h-2 rounded-full ${isTraining ? 'bg-green-500 animate-pulse' : 'bg-gray-500'}`} />
            <span className="text-sm text-dark-400">{isTraining ? 'Training' : 'Idle'}</span>
          </div>
        </div>

        <div className="space-y-4">
          <div>
            <div className="flex justify-between text-sm mb-2">
              <span>Round {currentRound} / {config.rounds}</span>
              <span className="font-bold">{progress.toFixed(1)}%</span>
            </div>
            <div className="h-3 bg-dark-800 rounded-full overflow-hidden">
              <motion.div
                initial={{ width: 0 }}
                animate={{ width: `${progress}%` }}
                className="h-full bg-gradient-to-r from-blue-500 to-purple-600"
              />
            </div>
          </div>

          <div className="grid grid-cols-4 gap-4">
            <div className="glass p-4 rounded-xl">
              <Clock className="w-5 h-5 text-blue-400 mb-2" />
              <div className="text-2xl font-bold">{currentRound}</div>
              <div className="text-xs text-dark-400">Current Round</div>
            </div>
            <div className="glass p-4 rounded-xl">
              <Database className="w-5 h-5 text-green-400 mb-2" />
              <div className="text-2xl font-bold">732</div>
              <div className="text-xs text-dark-400">Training Samples</div>
            </div>
            <div className="glass p-4 rounded-xl">
              <Zap className="w-5 h-5 text-yellow-400 mb-2" />
              <div className="text-2xl font-bold">2</div>
              <div className="text-xs text-dark-400">Active Clients</div>
            </div>
            <div className="glass p-4 rounded-xl">
              <Shield className="w-5 h-5 text-purple-400 mb-2" />
              <div className="text-2xl font-bold">ε={config.epsilon}</div>
              <div className="text-xs text-dark-400">Privacy Budget</div>
            </div>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Configuration */}
        <div className="glass rounded-2xl p-6">
          <div className="flex items-center gap-2 mb-6">
            <Settings className="w-5 h-5 text-blue-400" />
            <h2 className="text-xl font-bold">Training Configuration</h2>
          </div>

          <div className="space-y-4">
            <div>
              <label className="text-sm text-dark-400 mb-2 block">Training Rounds</label>
              <input
                type="number"
                value={config.rounds}
                onChange={(e) => setConfig({...config, rounds: parseInt(e.target.value)})}
                disabled={isTraining}
                className="w-full px-4 py-2 glass rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500/50 disabled:opacity-50"
              />
            </div>

            <div>
              <label className="text-sm text-dark-400 mb-2 block">Local Epochs</label>
              <input
                type="number"
                value={config.localEpochs}
                onChange={(e) => setConfig({...config, localEpochs: parseInt(e.target.value)})}
                disabled={isTraining}
                className="w-full px-4 py-2 glass rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500/50 disabled:opacity-50"
              />
            </div>

            <div>
              <label className="text-sm text-dark-400 mb-2 block">Batch Size</label>
              <input
                type="number"
                value={config.batchSize}
                onChange={(e) => setConfig({...config, batchSize: parseInt(e.target.value)})}
                disabled={isTraining}
                className="w-full px-4 py-2 glass rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500/50 disabled:opacity-50"
              />
            </div>

            <div>
              <label className="text-sm text-dark-400 mb-2 block">Learning Rate</label>
              <input
                type="number"
                step="0.0001"
                value={config.learningRate}
                onChange={(e) => setConfig({...config, learningRate: parseFloat(e.target.value)})}
                disabled={isTraining}
                className="w-full px-4 py-2 glass rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500/50 disabled:opacity-50"
              />
            </div>

            <div className="pt-4 border-t border-dark-700">
              <h3 className="text-sm font-semibold mb-3 flex items-center gap-2">
                <Shield className="w-4 h-4 text-purple-400" />
                Privacy Parameters
              </h3>
              
              <div className="space-y-3">
                <div>
                  <label className="text-sm text-dark-400 mb-2 block">Epsilon (ε)</label>
                  <input
                    type="number"
                    step="0.1"
                    value={config.epsilon}
                    onChange={(e) => setConfig({...config, epsilon: parseFloat(e.target.value)})}
                    disabled={isTraining}
                    className="w-full px-4 py-2 glass rounded-lg focus:outline-none focus:ring-2 focus:ring-purple-500/50 disabled:opacity-50"
                  />
                </div>

                <div>
                  <label className="text-sm text-dark-400 mb-2 block">Gradient Clip Norm</label>
                  <input
                    type="number"
                    step="0.1"
                    value={config.clipNorm}
                    onChange={(e) => setConfig({...config, clipNorm: parseFloat(e.target.value)})}
                    disabled={isTraining}
                    className="w-full px-4 py-2 glass rounded-lg focus:outline-none focus:ring-2 focus:ring-purple-500/50 disabled:opacity-50"
                  />
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Training Logs */}
        <div className="glass rounded-2xl p-6">
          <h2 className="text-xl font-bold mb-6">Training Logs</h2>
          
          <div className="space-y-2 max-h-[500px] overflow-y-auto custom-scrollbar">
            <AnimatePresence>
              {logs.slice().reverse().map((log, i) => (
                <motion.div
                  key={i}
                  initial={{ opacity: 0, x: -20 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: 20 }}
                  className="flex items-start gap-3 p-3 glass rounded-lg"
                >
                  {log.type === 'success' && <CheckCircle className="w-4 h-4 text-green-400 mt-0.5" />}
                  {log.type === 'error' && <AlertCircle className="w-4 h-4 text-red-400 mt-0.5" />}
                  {log.type === 'info' && <Zap className="w-4 h-4 text-blue-400 mt-0.5" />}
                  <div className="flex-1 min-w-0">
                    <div className="text-xs text-dark-500 mb-1">{log.time}</div>
                    <div className="text-sm">{log.message}</div>
                  </div>
                </motion.div>
              ))}
            </AnimatePresence>
          </div>
        </div>
      </div>
    </motion.div>
  )
}

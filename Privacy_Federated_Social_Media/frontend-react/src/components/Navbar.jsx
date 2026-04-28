import { Menu, Bell, Search, Activity } from 'lucide-react'
import { motion } from 'framer-motion'

export default function Navbar({ sidebarOpen, setSidebarOpen }) {
  return (
    <header className="h-16 glass border-b border-white/10 flex items-center justify-between px-6">
      <div className="flex items-center gap-4">
        <button
          onClick={() => setSidebarOpen(!sidebarOpen)}
          className="lg:hidden p-2 hover:bg-white/10 rounded-lg transition-colors"
        >
          <Menu className="w-5 h-5" />
        </button>

        <div className="hidden md:flex items-center gap-2 px-4 py-2 glass rounded-lg">
          <Search className="w-4 h-4 text-dark-400" />
          <input
            type="text"
            placeholder="Search..."
            className="bg-transparent border-none outline-none text-sm w-64 placeholder:text-dark-500"
          />
        </div>
      </div>

      <div className="flex items-center gap-4">
        {/* System Status */}
        <motion.div
          animate={{ scale: [1, 1.05, 1] }}
          transition={{ duration: 2, repeat: Infinity }}
          className="hidden sm:flex items-center gap-2 px-3 py-1.5 glass rounded-lg"
        >
          <Activity className="w-4 h-4 text-green-400" />
          <span className="text-sm font-medium text-green-400">System Online</span>
          <div className="w-2 h-2 rounded-full bg-green-400 animate-pulse" />
        </motion.div>

        {/* Notifications */}
        <button className="relative p-2 hover:bg-white/10 rounded-lg transition-colors">
          <Bell className="w-5 h-5" />
          <span className="absolute top-1 right-1 w-2 h-2 bg-red-500 rounded-full" />
        </button>

        {/* Profile */}
        <button className="flex items-center gap-3 px-3 py-2 hover:bg-white/10 rounded-lg transition-colors">
          <div className="w-8 h-8 rounded-full bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center text-sm font-bold">
            AI
          </div>
          <div className="hidden sm:block text-left">
            <p className="text-sm font-medium">AI User</p>
            <p className="text-xs text-dark-400">Admin</p>
          </div>
        </button>
      </div>
    </header>
  )
}

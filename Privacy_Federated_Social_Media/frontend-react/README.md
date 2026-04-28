# 🚀 Federated AI Sentiment Intelligence - Production Frontend

A world-class, enterprise-grade React dashboard for privacy-preserving federated learning sentiment analysis.

## ✨ Features

- 🎨 **Modern Design**: Glassmorphism, dark theme, smooth animations
- 📊 **Real-time Analytics**: Live sentiment prediction with confidence breakdown
- 🔒 **Privacy Metrics**: Visual differential privacy indicators (ε, δ)
- 🌐 **Federated Network**: Animated client-server visualization
- 📈 **Performance Charts**: Training progress, accuracy, loss tracking
- 🔔 **Live Activity Feed**: Real-time training events
- 📱 **Fully Responsive**: Desktop, tablet, mobile optimized
- ⚡ **Fast & Fluid**: Framer Motion animations, optimized performance

## 🛠️ Tech Stack

- **React 18** - UI library
- **Vite** - Build tool
- **Tailwind CSS** - Styling
- **Framer Motion** - Animations
- **Recharts** - Data visualization
- **Lucide React** - Icons
- **React Hot Toast** - Notifications

## 📦 Installation

```bash
cd frontend-react
npm install
```

## 🚀 Development

```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000)

## 🏗️ Build

```bash
npm run build
npm run preview
```

## 📁 Project Structure

```
src/
├── components/
│   ├── Sidebar.jsx           # Navigation sidebar
│   ├── Navbar.jsx             # Top navigation bar
│   └── dashboard/
│       ├── HeroSection.jsx    # Hero with stats
│       ├── SentimentPredictor.jsx  # Real-time prediction
│       ├── PrivacyMetrics.jsx      # Privacy indicators
│       ├── FederatedNetwork.jsx    # Network visualization
│       ├── PerformanceCharts.jsx   # Training charts
│       ├── LiveActivity.jsx        # Activity feed
│       └── WhyPrivacy.jsx          # Privacy info
├── pages/
│   ├── Dashboard.jsx          # Main dashboard
│   ├── Training.jsx           # Training page
│   ├── Clients.jsx            # Clients management
│   └── Analytics.jsx          # Analytics page
├── App.jsx                    # Main app component
├── main.jsx                   # Entry point
└── index.css                  # Global styles
```

## 🎨 Design System

### Colors
- **Primary**: Blue (#0ea5e9) to Purple (#a855f7)
- **Background**: Dark (#020617, #0f172a)
- **Accent**: Green (privacy), Red (negative), Yellow (neutral)

### Components
- **Glass Effect**: `backdrop-blur-xl` + `bg-white/5`
- **Gradients**: Multi-color gradients for visual appeal
- **Animations**: Smooth transitions with Framer Motion

## 🔌 API Integration

The frontend connects to the FastAPI backend at `http://localhost:8002`:

- `POST /api/predict` - Sentiment prediction
- `GET /api/privacy-tradeoff` - Privacy metrics
- `GET /api/health` - System status

## 🎯 Key Features Implemented

### 1. Real-Time Sentiment Prediction
- Input box with character counter
- Animated confidence bars (3-class)
- Instant results with visual feedback

### 2. Privacy Meter
- Semicircular gauge showing epsilon
- Color-coded privacy levels
- Live privacy budget tracking

### 3. Federated Network Visualization
- Animated client nodes
- Server-client connections
- Visual data flow indicators

### 4. Training Progress Charts
- Dual-axis line charts
- Accuracy vs Privacy budget
- Round-by-round progression

### 5. Live Activity Feed
- Real-time training events
- Client updates
- Aggregation notifications

### 6. Performance Dashboard
- Accuracy, Precision, Recall, F1
- Model comparison (DP vs Non-DP)
- Privacy-utility trade-off table

## 🚀 Deployment

### Vercel
```bash
npm run build
vercel --prod
```

### Netlify
```bash
npm run build
netlify deploy --prod --dir=dist
```

### Docker
```dockerfile
FROM node:18-alpine
WORKDIR /app
COPY package*.json ./
RUN npm install
COPY . .
RUN npm run build
EXPOSE 3000
CMD ["npm", "run", "preview"]
```

## 🎓 Perfect for Portfolios

This project demonstrates:
- ✅ Modern React patterns (hooks, context, composition)
- ✅ Advanced animations (Framer Motion)
- ✅ Responsive design (Tailwind CSS)
- ✅ API integration (REST)
- ✅ State management
- ✅ Production-ready code structure
- ✅ Enterprise UI/UX design
- ✅ Performance optimization

## 📝 License

MIT License - feel free to use for your portfolio!

## 🤝 Contributing

This is a portfolio project. Feel free to fork and customize!

---

Built with ❤️ for privacy-preserving AI

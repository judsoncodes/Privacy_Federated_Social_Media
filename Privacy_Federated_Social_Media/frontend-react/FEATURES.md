# React Frontend - Complete Feature List

## 🎨 Dashboard Page (Home)
- **Hero Section**: Animated background with bold headline
- **Real-Time Sentiment Predictor**: 
  - Text input with character counter
  - Live API integration
  - 3-class confidence bars (Positive/Negative/Neutral)
  - Animated result display with sentiment icons
- **Privacy Metrics**: Circular gauge showing ε and δ values
- **Federated Network Visualization**: 2-client network topology
- **Performance Charts**: Dual-axis accuracy/loss tracking
- **Live Activity Feed**: Real-time training events
- **Why Privacy Section**: Educational content about privacy

## 🎯 Training Page
- **Training Control Center**:
  - Start/Pause/Reset controls
  - Real-time progress tracking
  - Round counter with progress bar
  
- **Training Configuration**:
  - Training rounds (adjustable)
  - Local epochs (adjustable)
  - Batch size (adjustable)
  - Learning rate (adjustable)
  - Privacy parameters (ε, clip norm)
  
- **Live Statistics**:
  - Current round tracker
  - Total training samples (732)
  - Active clients (2)
  - Privacy budget display
  
- **Training Logs**:
  - Real-time event logging
  - Color-coded messages (info/success/error)
  - Scrollable log viewer
  - Timestamp for each event

## 👥 Clients Page
- **Overview Statistics**:
  - Total clients count
  - Active clients indicator
  - Total samples across network
  - Average accuracy
  - Privacy compliance status
  
- **Client Cards** (2 clients):
  - Client name and location
  - Status indicator (active/inactive)
  - Sample count per client
  - Individual accuracy metrics
  - Network latency
  - Data distribution visualization (Positive/Negative/Neutral)
  - Last update timestamp
  - Training rounds participated
  
- **Network Topology Visualization**:
  - Central server node
  - Client nodes with connection lines
  - Animated network diagram
  - Real-time status indicators

## 📊 Analytics Page
- **Key Metrics Dashboard**:
  - Model accuracy (88.2%)
  - Privacy budget (ε = 2.0, δ = 1×10⁻⁵)
  - Training rounds completed
  - Total samples processed
  
- **Performance Over Rounds**:
  - Line chart showing accuracy progression
  - Loss reduction over time
  - Interactive tooltips
  
- **Sentiment Distribution**:
  - Pie chart with 3 classes
  - Percentage breakdown
  - Color-coded visualization
  
- **Model Comparison**:
  - Radar chart comparing Federated vs Centralized vs Local
  - 5 metrics: Accuracy, Precision, Recall, F1-Score, Privacy
  - Visual performance comparison
  
- **Privacy Budget Consumption**:
  - Epsilon growth over rounds
  - Noise level tracking
  - Privacy-utility trade-off visualization
  
- **Client Contribution**:
  - Bar chart showing samples per client
  - Accuracy comparison between clients
  
- **Detailed Metrics Table**:
  - Round-by-round breakdown
  - Accuracy, Loss, Epsilon values
  - Privacy score with progress bars
  - Status indicators
  
- **Privacy-Utility Trade-off Analysis**:
  - 3 scenarios: Strong/Balanced/Weak privacy
  - Privacy score vs Accuracy comparison
  - Educational insights

## 🎨 Design Features
- **Dark Theme**: Professional dark mode throughout
- **Glassmorphism**: Frosted glass effects on cards
- **Smooth Animations**: Framer Motion for all transitions
- **Responsive Design**: Works on desktop, tablet, mobile
- **Custom Scrollbars**: Styled scrollbars matching theme
- **Gradient Accents**: Blue-purple-pink gradients
- **Interactive Charts**: Recharts with custom styling
- **Toast Notifications**: Real-time feedback
- **Loading States**: Animated loaders
- **Hover Effects**: Micro-interactions on all buttons
- **Icon System**: Lucide React icons throughout

## 🔧 Technical Stack
- **React 18**: Latest React features
- **Vite**: Lightning-fast build tool
- **Tailwind CSS**: Utility-first styling
- **Framer Motion**: Advanced animations
- **Recharts**: Data visualization
- **Lucide React**: Icon library
- **React Hot Toast**: Notifications
- **API Proxy**: Seamless backend integration

## 🚀 Running the Application
```bash
cd Privacy_Federated_Social_Media/frontend-react
npm run dev
```

Access at: **http://localhost:3000**

API automatically proxied from: **http://localhost:8002**

## 📱 Navigation
- **Dashboard**: Main overview and sentiment prediction
- **Training**: Configure and monitor training sessions
- **Clients**: Manage federated learning participants
- **Analytics**: Deep insights and visualizations

All pages feature smooth transitions, consistent styling, and production-grade UI/UX.

# 🚀 Quick Setup Guide

## Prerequisites
- Node.js 18+ installed
- Backend API running on port 8002

## Step 1: Install Dependencies
```bash
cd Privacy_Federated_Social_Media/frontend-react
npm install
```

## Step 2: Start Development Server
```bash
npm run dev
```

## Step 3: Open Browser
Navigate to: **http://localhost:3000**

## Step 4: Test the Application

### Authentication
- The app auto-connects to the API
- Uses `dev_key_api_user` for authentication

### Try Sentiment Analysis
1. Type text in the input box
2. Click "Analyze Sentiment"
3. See real-time results with confidence bars

### Example Texts
- **Positive**: "This is absolutely amazing and fantastic!"
- **Negative**: "This is terrible and awful!"
- **Neutral**: "The product is okay"

## Troubleshooting

### API Connection Failed
- Ensure backend is running: `python api_simple.py`
- Check API is on port 8002
- Verify CORS is enabled

### Build Errors
```bash
rm -rf node_modules package-lock.json
npm install
```

### Port Already in Use
```bash
# Change port in vite.config.js
server: { port: 3001 }
```

## Production Build
```bash
npm run build
npm run preview
```

Build output will be in `dist/` folder.

## 🎨 Customization

### Change Theme Colors
Edit `tailwind.config.js`:
```js
colors: {
  primary: { ... },  // Your brand colors
}
```

### Modify API Endpoint
Edit `vite.config.js`:
```js
proxy: {
  '/api': {
    target: 'http://your-api-url',
  }
}
```

## 📱 Mobile Testing
- Open on mobile: `http://your-ip:3000`
- Responsive design works on all devices

## 🚀 Deploy to Production

### Vercel (Recommended)
1. Push to GitHub
2. Import in Vercel
3. Deploy automatically

### Netlify
```bash
npm run build
netlify deploy --prod --dir=dist
```

### Custom Server
```bash
npm run build
# Serve dist/ folder with any static server
```

---

Need help? Check the main README.md for detailed documentation.

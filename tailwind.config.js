/** Compiled to app/static/css/tailwind.css and committed, so the app never
 *  loads anything from a CDN. Rebuild with: npm run build:css  */
module.exports = {
  content: ['./app/templates/**/*.html', './app/static/js/**/*.js'],
  theme: {
    extend: {
      colors: {
        brand: {
          50: '#eef7f9', 100: '#d9eaee', 200: '#b9d7de', 300: '#8ebbc5',
          400: '#5e97a5', 500: '#2d7b8f', 600: '#12647a', 700: '#0b4a5a',
          800: '#083b48',
        },
      },
      fontFamily: {
        sans: ['Segoe UI', 'Microsoft YaHei UI', 'PingFang SC', 'system-ui', '-apple-system', 'Roboto', 'Helvetica Neue', 'sans-serif'],
        mono: ['ui-monospace', 'SFMono-Regular', 'Consolas', 'Liberation Mono', 'monospace'],
      },
    },
  },
  plugins: [],
};

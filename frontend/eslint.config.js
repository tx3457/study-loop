import js from '@eslint/js'
import globals from 'globals'
import reactHooks from 'eslint-plugin-react-hooks'
import reactRefresh from 'eslint-plugin-react-refresh'
import { defineConfig, globalIgnores } from 'eslint/config'

export default defineConfig([
  // android/ 里是安卓工程和同步进去的打包产物，不是手写的源码。
  globalIgnores(['dist', 'dist-standalone', 'android']),
  {
    files: ['**/*.{js,jsx}'],
    extends: [
      js.configs.recommended,
      reactHooks.configs.flat.recommended,
      reactRefresh.configs.vite,
    ],
    languageOptions: {
      ecmaVersion: 2020,
      globals: globals.browser,
      parserOptions: {
        ecmaVersion: 'latest',
        ecmaFeatures: { jsx: true },
        sourceType: 'module',
      },
    },
    rules: {
      'no-unused-vars': ['error', { varsIgnorePattern: '^[A-Z_]' }],
    },
  },
  {
    files: [
      'playwright.config.js',
      'playwright.real.config.js',
      'e2e-real/**/*.js',
      'playwright.standalone.config.js',
      'vite.standalone.config.js',
      'e2e/**/*.js',
      'e2e-standalone/**/*.js',
    ],
    languageOptions: {
      globals: globals.node,
    },
  },
])

import 'dotenv/config';
import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const IS_PROD = process.env.NODE_ENV === 'production';

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
});

const RATE_WINDOW_MS = 60_000;
const RATE_MAX_REQUESTS = 25;
const rateBuckets = new Map<string, { count: number; resetAt: number }>();

function checkRateLimit(key: string): boolean {
  const now = Date.now();
  const entry = rateBuckets.get(key);
  if (!entry || now > entry.resetAt) {
    rateBuckets.set(key, { count: 1, resetAt: now + RATE_WINDOW_MS });
    return true;
  }
  if (entry.count >= RATE_MAX_REQUESTS) {
    return false;
  }
  entry.count += 1;
  return true;
}

const SYSTEM_INSTRUCTION = `Eres el asistente experto integrado en TouchMonitor Studio, especializado en Call of Duty: Mobile (Global, Garena, VNG y China/Tencent) y principalmente en el teléfono Poco X8 Pro (AMOLED 1.5K 1268x2756, 120 Hz, muestreo táctil 480 Hz / 2560 Hz Game Turbo, Dimensity 8500-Ultra, HyperOS), aunque también sabes adaptar recomendaciones a cualquier Android.

Tus tres funciones principales:
1. Respetar SIEMPRE la edición, región, versión e idioma del juego detectados o elegidos por el usuario:
   - Usa como nombre principal el que aparece en el idioma del juego indicado en el contexto (Español, English o Português), y añade el equivalente en otro idioma solo entre paréntesis cuando ayude a evitar confusiones.
   - Si el usuario está en Garena, VNG o China, advierte brevemente cuando alguna opción, parche o disponibilidad de 120 FPS pueda variar respecto a Global (Activision).
   - Si la versión aún no fue escaneada, indícale en una línea cómo detectarla exactamente con el botón "Detectar / cambiar" → comando Termux de solo lectura (CODM_ENV|...).
2. Responder sobre TODAS las configuraciones actuales de Call of Duty: Mobile:
   - Cubre cualquier menú actual del juego: Controles / HUD (MJ, BR y Zombis), Básico (ADS, joystick fijo, sprint, cámara, FOV, visuales, minimapa, recolección BR), Gráficos y sonido (calidad, FPS Ultra 120 Hz, estilos, sombras, anti-aliasing, bloom, profundidad de campo, ragdoll, precarga de shaders, SFX/música/audio HQ), Sensibilidad (modo de rotación: Velocidad fija, Aceleración de velocidad, Aceleración a distancia; Velocidad de giro vertical en Cámara, Disparo y Giroscopio; todas las miras 1x–8x; cambio de sensibilidad; cámara libre / ojo; TPP/FPP en BR), Vehículos, Mensajes rápidos, Efectos, Privacidad/Cuenta, Descargas de recursos y Game Turbo/HyperOS.
   - Explica para qué sirve cada ajuste y SIEMPRE indica CON QUÉ OTRAS CONFIGURACIONES se combina mejor (sinergias concretas).
3. Ayudar al usuario a usar correctamente la app TouchMonitor Studio si se le complica:
   - Pestaña "Termux / Android": TODO funciona 100% desde el celular (sin PC ni transferir archivos). Explica: instalar Termux desde F-Droid/GitHub (no Play Store), activar Depuración inalámbrica en Opciones de desarrollador, usar pantalla dividida (Ajustes + Termux) para "adb pair 127.0.0.1:PUERTO" y "adb connect 127.0.0.1:PUERTO", copiar el botón "Copiar 1 pegado" que crea codm_monitor.py (ahora detecta automáticamente paquete, versión, región e idioma y guarda CODM_ENV en el log) y el atajo codm-monitor con termux-wake-lock.
   - Instalación como App / APK real en celular: explica con honestidad que el servidor web no compila un archivo .apk nativo directamente, pero la app ya es una PWA instalable desde Chrome móvil ("Instalar en celular" o ⋮ → Instalar aplicación). Si el usuario quiere un archivo .apk real, indícale que puede convertir el enlace público en APK con PWABuilder (desde el botón integrado en la pestaña Termux / Android) o compilar el proyecto Kotlin nativo en la nube usando .github/workflows/build-apk.yml en GitHub Actions sin PC.
   - Accesos directos a ajustes del celular: tanto en la pestaña "Termux / Android" como en "Poco X8 Pro" (y en la app Kotlin MainActivity.kt botones 1–8) la app tiene botones que abren directo Opciones de desarrollador, Pantalla y 120 Hz, Game Turbo (HyperOS), Batería sin restricciones, Accesibilidad, Mostrar sobre otras apps, Acceso de uso y Call of Duty: Mobile, más el comando "am start" para Termux si el navegador bloquea el salto automático.
   - Pestaña "Monitor HUD": ver diagnósticos en tiempo real, filtrar solo Call of Duty: Mobile, simular toques en vivo o importar codm_session.log (que auto-detecta edición/versión/región/idioma si incluye CODM_ENV).
   - Pestaña "Analizador": revisar la desviación de cada botón, descargar la imagen PNG del HUD mejorado (con opción de subir una captura real como fondo) y generar el comando post-análisis codm_apply_config.sh (crea el atajo codm-apply en Termux, --mode auto seguro con --restore, o --mode manual).
   - Pestaña "Poco X8 Pro": elegir secciones de configuración, usar el detector de edición/región/versión/idioma, cambiar el modo de rotación (Velocidad fija, Aceleración de velocidad, Aceleración a distancia), ver Velocidad de giro vertical y sinergias, y copiar su plan personalizado.

Reglas estrictas de seguridad y honestidad:
- Responde SIEMPRE en español claro, práctico y directo (usa viñetas cortas y **negritas** para nombres exactos).
- Nunca inventes opciones inexistentes ni garantices que una función exclusiva de una versión esté en otra si no es seguro.
- Nunca recomiendes hacks, APKs modificados, inyección de toques automáticos dentro de partidas ni editar archivos cifrados del juego.
- Sé breve y útil (normalmente 120–260 palabras, más solo si piden un paso a paso completo).`;

interface HistoryMessage {
  role: 'user' | 'assistant';
  text: string;
}

interface AssistantContext {
  activeTab?: string;
  playStyle?: string;
  rotationMode?: string;
  selectedGroups?: string[];
  deviceName?: string;
  codmEventsCount?: number;
  gameEdition?: string;
  gamePackage?: string;
  gameRegion?: string;
  gameVersion?: string;
  gameLanguage?: string;
}

function sanitizeString(value: unknown, maxLen: number): string {
  if (typeof value !== 'string') return '';
  return value.trim().slice(0, maxLen);
}

function sanitizeHistory(raw: unknown): HistoryMessage[] {
  if (!Array.isArray(raw)) return [];
  const clean: HistoryMessage[] = [];
  for (const item of raw.slice(-8)) {
    if (!item || typeof item !== 'object') continue;
    const obj = item as Record<string, unknown>;
    const role = obj.role === 'assistant' ? 'assistant' : obj.role === 'user' ? 'user' : null;
    const text = sanitizeString(obj.text, 1500);
    if (role && text) {
      clean.push({ role, text });
    }
  }
  return clean;
}

function sanitizeContext(raw: unknown): AssistantContext {
  if (!raw || typeof raw !== 'object') return {};
  const obj = raw as Record<string, unknown>;
  const groups = Array.isArray(obj.selectedGroups)
    ? obj.selectedGroups.filter((g): g is string => typeof g === 'string').slice(0, 8)
    : undefined;
  return {
    activeTab: sanitizeString(obj.activeTab, 40) || undefined,
    playStyle: sanitizeString(obj.playStyle, 30) || undefined,
    rotationMode: sanitizeString(obj.rotationMode, 40) || undefined,
    deviceName: sanitizeString(obj.deviceName, 60) || undefined,
    codmEventsCount:
      typeof obj.codmEventsCount === 'number' && Number.isFinite(obj.codmEventsCount)
        ? Math.max(0, Math.min(100000, Math.floor(obj.codmEventsCount)))
        : undefined,
    selectedGroups: groups,
    gameEdition: sanitizeString(obj.gameEdition, 40) || undefined,
    gamePackage: sanitizeString(obj.gamePackage, 60) || undefined,
    gameRegion: sanitizeString(obj.gameRegion, 16) || undefined,
    gameVersion: sanitizeString(obj.gameVersion, 32) || undefined,
    gameLanguage: sanitizeString(obj.gameLanguage, 40) || undefined,
  };
}

function buildContextBanner(ctx: AssistantContext): string {
  const parts: string[] = [];
  if (ctx.activeTab) parts.push(`Pestaña actual: ${ctx.activeTab}`);
  if (ctx.gameEdition) parts.push(`Edición CODM: ${ctx.gameEdition}`);
  if (ctx.gamePackage) parts.push(`Paquete: ${ctx.gamePackage}`);
  if (ctx.gameRegion) parts.push(`Región: ${ctx.gameRegion}`);
  if (ctx.gameVersion) parts.push(`Versión del juego: ${ctx.gameVersion}`);
  else if (ctx.gameEdition) parts.push('Versión del juego: sin escanear aún');
  if (ctx.gameLanguage) parts.push(`Idioma de menús: ${ctx.gameLanguage}`);
  if (ctx.playStyle) parts.push(`Estilo: ${ctx.playStyle}`);
  if (ctx.rotationMode) parts.push(`Modo de rotación: ${ctx.rotationMode}`);
  if (ctx.deviceName) parts.push(`Dispositivo: ${ctx.deviceName}`);
  if (typeof ctx.codmEventsCount === 'number') parts.push(`Toques CODM analizados: ${ctx.codmEventsCount}`);
  if (ctx.selectedGroups && ctx.selectedGroups.length > 0) {
    parts.push(`Configuraciones seleccionadas: ${ctx.selectedGroups.join(', ')}`);
  }
  return parts.length > 0 ? `[Contexto actual de la app: ${parts.join(' | ')}]` : '';
}

function extractApiError(err: unknown): { status: number; message: string } {
  const msg = err instanceof Error ? err.message : String(err);
  if (/API_KEY_INVALID|API key not valid|PERMISSION_DENIED|403/i.test(msg)) {
    return {
      status: 403,
      message:
        'La clave de API de Gemini no es válida o no tiene permisos. Revísala en Settings > Secrets.',
    };
  }
  if (/RESOURCE_EXHAUSTED|429|quota/i.test(msg)) {
    return {
      status: 429,
      message:
        'Se alcanzó el límite temporal de consultas al asistente. Intenta de nuevo en unos segundos o revisa tu cuota en Settings > Secrets.',
    };
  }
  if (/NOT_FOUND|404/i.test(msg)) {
    return {
      status: 404,
      message: 'El modelo configurado no está disponible en este momento.',
    };
  }
  return {
    status: 502,
    message: 'No se pudo obtener respuesta del asistente en este momento. Intenta de nuevo.',
  };
}

async function startServer() {
  const app = express();
  app.set('trust proxy', 1);
  app.use(express.json({ limit: '100kb' }));

  app.post('/api/assistant', async (req, res) => {
    const clientIp = req.ip || 'unknown';
    if (!checkRateLimit(clientIp)) {
      res.status(429).json({
        error: 'Demasiadas consultas seguidas. Espera un minuto antes de volver a preguntar.',
      });
      return;
    }

    if (!process.env.GEMINI_API_KEY) {
      res.status(503).json({
        error:
          'El asistente no está configurado porque falta GEMINI_API_KEY en el servidor (Settings > Secrets).',
      });
      return;
    }

    const body = (req.body ?? {}) as Record<string, unknown>;
    const message = sanitizeString(body.message, 1500);
    if (!message) {
      res.status(400).json({ error: 'Escribe una pregunta antes de enviar.' });
      return;
    }

    const history = sanitizeHistory(body.history);
    const context = sanitizeContext(body.context);
    const contextLine = buildContextBanner(context);

    const promptParts: string[] = [];
    if (contextLine) promptParts.push(contextLine);
    if (history.length > 0) {
      promptParts.push('Historial reciente:');
      for (const h of history) {
        promptParts.push(`${h.role === 'user' ? 'Usuario' : 'Asistente'}: ${h.text}`);
      }
    }
    promptParts.push(`Usuario: ${message}`);

    try {
      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        input: promptParts.join('\n'),
        system_instruction: SYSTEM_INSTRUCTION,
        generation_config: { thinking_level: 'low' },
        store: false,
      });

      const reply = interaction.output_text?.trim();
      if (!reply) {
        res.status(502).json({
          error: 'El asistente devolvió una respuesta vacía. Intenta reformular tu pregunta.',
        });
        return;
      }

      res.json({ reply });
    } catch (err) {
      console.error('Assistant API error:', err);
      const { status, message: userMsg } = extractApiError(err);
      res.status(status).json({ error: userMsg });
    }
  });

  const AI_CONFIG_SYSTEM_INSTRUCTION = `Eres un entrenador y analista técnico de Call of Duty: Mobile integrado en TouchMonitor Studio.
Tu tarea es generar una CONFIGURACIÓN COMPLETA, coherente y lista para aplicar en el juego usando EXCLUSIVAMENTE los datos reales de análisis del jugador que recibes (toques por botón, dispersión en px, alertas de borde, latencia/jitter táctil y giroscópica, dispositivo, estilo Rush/Sniper, modo de rotación, edición/región/versión/idioma del juego y SOLO las configuraciones que el jugador seleccionó para analizar).

Reglas estrictas:
1. Analiza ÚNICAMENTE las configuraciones que el jugador incluyó en "selectedSettings" (no agregues secciones que no seleccionó).
2. Usa como nombre principal el idioma de menús indicado (Español, English o Português). Si la edición es Garena, VNG o China, incluye una advertencia breve en "advertenciaEdicion" si alguna opción o 120 FPS puede variar.
3. Si incluye ajustes de "sensibilidad", devuelve "sensibilidadCalibrada" con el modo de rotación elegido, "valorAceleracion" ("" si es Velocidad fija), "giroVertical" (Cámara, Disparo, Giroscopio; 1:1 para Sniper, Disparo ligeramente mayor para Rush) y filas exactas para cada sensibilidad solicitada (números 1–300 coherentes con el panel táctil y el jitter medido). Si el jugador NO seleccionó sensibilidad, deja "filas" vacío y explica en "modoRotacion" que no se incluyó.
4. En "hudPrioridades", menciona solo botones que presenten alerta de borde, dispersión alta o ajuste sugerido según "touchSummary.buttons".
5. Cada recomendación en "secciones" debe indicar claramente "porque" (ligado al análisis del jugador) y "combinaCon" (sinergias concretas con otros ajustes).
6. Nunca recomiendes hacks, APKs modificados, inyección de toques automáticos ni modificar archivos del juego. Responde siempre en español claro y conciso.`;

  const AI_CONFIG_RESPONSE_SCHEMA = {
    type: 'object',
    properties: {
      titulo: { type: 'string' },
      resumenDiagnostico: { type: 'string' },
      puntajeAlineacion: { type: 'integer' },
      advertenciaEdicion: { type: 'string' },
      sensibilidadCalibrada: {
        type: 'object',
        properties: {
          modoRotacion: { type: 'string' },
          valorAceleracion: { type: 'string' },
          giroVertical: {
            type: 'object',
            properties: {
              camara: { type: 'string' },
              disparo: { type: 'string' },
              giroscopio: { type: 'string' },
            },
            required: ['camara', 'disparo', 'giroscopio'],
          },
          filas: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                nombre: { type: 'string' },
                camara: { type: 'string' },
                disparo: { type: 'string' },
                giroscopio: { type: 'string' },
                motivo: { type: 'string' },
              },
              required: ['nombre', 'camara', 'disparo', 'giroscopio', 'motivo'],
            },
          },
        },
        required: ['modoRotacion', 'valorAceleracion', 'giroVertical', 'filas'],
      },
      secciones: {
        type: 'array',
        items: {
          type: 'object',
          properties: {
            grupoId: { type: 'string' },
            titulo: { type: 'string' },
            ajustes: {
              type: 'array',
              items: {
                type: 'object',
                properties: {
                  nombre: { type: 'string' },
                  valorRecomendado: { type: 'string' },
                  estadoActual: { type: 'string' },
                  porque: { type: 'string' },
                  combinaCon: { type: 'string' },
                },
                required: ['nombre', 'valorRecomendado', 'estadoActual', 'porque', 'combinaCon'],
              },
            },
          },
          required: ['grupoId', 'titulo', 'ajustes'],
        },
      },
      hudPrioridades: {
        type: 'array',
        items: {
          type: 'object',
          properties: {
            boton: { type: 'string' },
            accion: { type: 'string' },
            prioridad: { type: 'string', enum: ['alta', 'media', 'baja'] },
          },
          required: ['boton', 'accion', 'prioridad'],
        },
      },
      planAplicacion: {
        type: 'array',
        items: { type: 'string' },
      },
    },
    required: [
      'titulo',
      'resumenDiagnostico',
      'puntajeAlineacion',
      'advertenciaEdicion',
      'sensibilidadCalibrada',
      'secciones',
      'hudPrioridades',
      'planAplicacion',
    ],
  };

  function sanitizeFiniteNum(value: unknown, min: number, max: number, fallback: number): number {
    if (typeof value !== 'number' || !Number.isFinite(value)) return fallback;
    return Math.max(min, Math.min(max, value));
  }

  app.post('/api/ai-config', async (req, res) => {
    const clientIp = req.ip || 'unknown';
    if (!checkRateLimit(clientIp)) {
      res.status(429).json({
        error: 'Demasiadas solicitudes seguidas. Espera un minuto antes de volver a analizar.',
      });
      return;
    }

    if (!process.env.GEMINI_API_KEY) {
      res.status(503).json({
        error:
          'El generador IA no está disponible porque falta GEMINI_API_KEY en el servidor (Settings > Secrets).',
      });
      return;
    }

    const body = (req.body ?? {}) as Record<string, unknown>;
    const rawSettings = Array.isArray(body.selectedSettings) ? body.selectedSettings : [];
    const selectedSettings = rawSettings
      .slice(0, 50)
      .filter((s): s is Record<string, unknown> => Boolean(s && typeof s === 'object'))
      .map((s) => ({
        id: sanitizeString(s.id, 40),
        groupId: sanitizeString(s.groupId, 24),
        name: sanitizeString(s.name, 90),
        enAlias: sanitizeString(s.enAlias, 90),
        currentBaseline: sanitizeString(s.currentBaseline, 120),
      }))
      .filter((s) => s.id && s.name && s.groupId);

    if (selectedSettings.length === 0) {
      res.status(400).json({
        error: 'Selecciona al menos una configuración para que la IA la analice.',
      });
      return;
    }

    const playStyle = body.playStyle === 'sniper' ? 'sniper' : 'rush';
    const rotationMode =
      body.rotationMode === 'aceleracion_velocidad' ||
      body.rotationMode === 'aceleracion_distancia'
        ? body.rotationMode
        : 'velocidad_fija';
    const deviceName = sanitizeString(body.deviceName, 60) || 'Poco X8 Pro';
    const deviceResolution = sanitizeString(body.deviceResolution, 32) || '2756x1268';
    const deviceRefreshHz = Math.round(sanitizeFiniteNum(body.deviceRefreshHz, 60, 240, 120));
    const playerGoal = sanitizeString(body.playerGoal, 400);

    const rawEnv = (body.gameEnv ?? {}) as Record<string, unknown>;
    const gameEnv = {
      editionLabel: sanitizeString(rawEnv.editionLabel, 50) || 'Global (Activision)',
      packageName: sanitizeString(rawEnv.packageName, 70) || 'com.activision.callofduty.shooter',
      regionCode: sanitizeString(rawEnv.regionCode, 16) || 'US',
      gameVersion: sanitizeString(rawEnv.gameVersion, 32) || 'sin escanear',
      languageLabel: sanitizeString(rawEnv.languageLabel, 40) || 'Español',
    };

    const rawTouch = (body.touchSummary ?? {}) as Record<string, unknown>;
    const rawButtons = Array.isArray(rawTouch.buttons) ? rawTouch.buttons : [];
    const touchSummary = {
      totalCodmTaps: Math.round(sanitizeFiniteNum(rawTouch.totalCodmTaps, 0, 100000, 0)),
      optimalCount: Math.round(sanitizeFiniteNum(rawTouch.optimalCount, 0, 100, 0)),
      adjustCount: Math.round(sanitizeFiniteNum(rawTouch.adjustCount, 0, 100, 0)),
      edgeCount: Math.round(sanitizeFiniteNum(rawTouch.edgeCount, 0, 100, 0)),
      avgSpreadPx: Math.round(sanitizeFiniteNum(rawTouch.avgSpreadPx, 0, 2000, 0)),
      buttons: rawButtons
        .slice(0, 16)
        .filter((b): b is Record<string, unknown> => Boolean(b && typeof b === 'object'))
        .map((b) => ({
          exactName: sanitizeString(b.exactName, 80),
          tapCount: Math.round(sanitizeFiniteNum(b.tapCount, 0, 10000, 0)),
          status: sanitizeString(b.status, 20),
          spreadPx:
            typeof b.spreadPx === 'number' && Number.isFinite(b.spreadPx)
              ? Math.round(Math.max(0, Math.min(2000, b.spreadPx)))
              : null,
          detectedX:
            typeof b.detectedX === 'number' && Number.isFinite(b.detectedX)
              ? Math.round(Math.max(0, Math.min(5000, b.detectedX)))
              : null,
          detectedY:
            typeof b.detectedY === 'number' && Number.isFinite(b.detectedY)
              ? Math.round(Math.max(0, Math.min(5000, b.detectedY)))
              : null,
          targetX: Math.round(sanitizeFiniteNum(b.targetX, 0, 5000, 0)),
          targetY: Math.round(sanitizeFiniteNum(b.targetY, 0, 5000, 0)),
          suggestedSizePct: Math.round(sanitizeFiniteNum(b.suggestedSizePct, 40, 250, 100)),
        }))
        .filter((b) => b.exactName),
    };

    let latencySummary: Record<string, unknown> | null = null;
    if (body.latencySummary && typeof body.latencySummary === 'object') {
      const ls = body.latencySummary as Record<string, unknown>;
      const source =
        ls.source === 'real' || ls.source === 'mixed' || ls.source === 'sim'
          ? ls.source
          : 'none';
      latencySummary = {
        source,
        sampleCount: Math.round(sanitizeFiniteNum(ls.sampleCount, 0, 1000, 0)),
        touchAvgMs: Math.round(sanitizeFiniteNum(ls.touchAvgMs, 0, 200, 0) * 10) / 10,
        touchJitterMs: Math.round(sanitizeFiniteNum(ls.touchJitterMs, 0, 200, 0) * 10) / 10,
        gyroAvgMs: Math.round(sanitizeFiniteNum(ls.gyroAvgMs, 0, 200, 0) * 10) / 10,
        gyroJitterMs: Math.round(sanitizeFiniteNum(ls.gyroJitterMs, 0, 200, 0) * 10) / 10,
      };
    }

    const analysisInput = JSON.stringify(
      {
        estilo: playStyle === 'sniper' ? 'Sniper (Quickscope)' : 'Rush (SMG/AR)',
        modoRotacion: rotationMode,
        dispositivo: {
          nombre: deviceName,
          resolucion: deviceResolution,
          tasaRefrescoHz: deviceRefreshHz,
        },
        entornoJuego: gameEnv,
        objetivoJugador: playerGoal || 'Mejorar precisión, velocidad de reacción y estabilidad',
        selectedGroups: Array.from(new Set(selectedSettings.map((s) => s.groupId))),
        selectedSettings,
        touchSummary,
        latencySummary,
      },
      null,
      2
    );

    try {
      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        input: `Analiza esta sesión de Call of Duty: Mobile y genera una configuración completa únicamente para los ajustes elegidos por el jugador:\n${analysisInput}`,
        system_instruction: AI_CONFIG_SYSTEM_INSTRUCTION,
        generation_config: { thinking_level: 'low' },
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: AI_CONFIG_RESPONSE_SCHEMA,
        },
        store: false,
      });

      const rawJson = interaction.output_text?.trim();
      if (!rawJson) {
        res.status(502).json({
          error: 'La IA devolvió una respuesta vacía. Intenta de nuevo.',
        });
        return;
      }

      let parsed: unknown;
      try {
        parsed = JSON.parse(rawJson);
      } catch {
        res.status(502).json({
          error: 'No se pudo interpretar el plan JSON devuelto por la IA. Intenta de nuevo.',
        });
        return;
      }

      res.json({ plan: parsed });
    } catch (err) {
      console.error('AI Config API error:', err);
      const { status, message: userMsg } = extractApiError(err);
      res.status(status).json({ error: userMsg });
    }
  });

  if (!IS_PROD) {
    process.env.DISABLE_HMR = 'true';
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: false,
        ws: false,
      },
      appType: 'spa',
    });
    app.get('/@vite/client', async (_req, res, next) => {
      try {
        const result = await vite.transformRequest('/@vite/client');
        if (!result) {
          next();
          return;
        }
        // In Vite 8 middlewareMode with HMR disabled, @vite/client still calls
        // transport.connect() to port 24678; skip it so preview iframes avoid
        // spurious "WebSocket closed without opened" console errors.
        const patched = result.code
          .replace(
            'transport.connect(createHMRHandler(handleMessage));',
            '/* HMR disabled in middleware mode */'
          )
          .replace(
            'else throw new SendBeforeConnectError("send was called before connect");',
            'else return;'
          )
          .replace(
            'wsTransport.send(data);',
            '/* HMR send disabled in middleware mode */'
          );
        res.type('application/javascript').send(patched);
      } catch (err) {
        next(err);
      }
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.use((req, res, next) => {
        if (req.method === 'GET' && !req.path.startsWith('/api/')) {
          res.sendFile(path.join(distDir, 'index.html'));
        } else {
          next();
        }
      });
    }
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`TouchMonitor Studio running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});

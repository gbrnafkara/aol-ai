import { useState } from "react";
import {
  View, Text, Image, TextInput, Pressable, ScrollView,
  ActivityIndicator, StyleSheet, SafeAreaView, Platform, StatusBar as RNStatusBar,
} from "react-native";
import { StatusBar } from "expo-status-bar";
import * as ImagePicker from "expo-image-picker";
import { DEFAULT_API_URL, LABEL_INFO } from "./src/config";
import {File as ExpoFile} from 'expo-file-system'

const FALLBACK = {
  title: "Perlu perhatian",
  note: "Model mendeteksi gejala pada daun ini.",
  color: "#B5471F",
  bg: "#F8E9E1",
};

export default function App() {
  const [apiUrl, setApiUrl] = useState(DEFAULT_API_URL);
  const [showSettings, setShowSettings] = useState(false);
  const [photo, setPhoto] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [serverStatus, setServerStatus] = useState(null);

  const base = apiUrl.trim().replace(/\/+$/, "");

  const fetchWithTimeout = async (url, options = {}, ms = 30000) => {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), ms);
    try {
      return await fetch(url, { ...options, signal: ctrl.signal });
    } finally {
      clearTimeout(t);
    }
  };

  const checkServer = async () => {
    setServerStatus("Memeriksa...");
    try {
      const r = await fetchWithTimeout(`${base}/health`, {}, 5000);
      if (!r.ok) throw new Error();
      setServerStatus("Server terhubung");
    } catch {
      setServerStatus("Server tidak terjangkau");
    }
  };

  const predict = async (asset) => {
    setPhoto(asset);
    setResult(null);
    setError(null);
    setLoading(true);
    try {
      // const form = new FormData();
      // form.append("file", {
      //   uri: asset.uri,
      //   name: "leaf.jpg",
      //   type: asset.mimeType || "image/jpeg",
      // });
      // const r = await fetchWithTimeout(`${base}/predict`, { method: "POST", body: form });
      // if (!r.ok) {
      //   const body = await r.json().catch(() => ({}));
      //   throw new Error(body.detail || `Server mengembalikan status ${r.status}`);
      // }
      // const data = await r.json();
      // if(
      //   !data.label ||
      //   typeof data.confidence !== "number" ||
      //   !data.probabilities ||
      //   typeof data.probabilities !== "object"
      // ) {
      //   throw new Error("Format respons server tidak valid");
      // }
      // setResult(await r.json());

      const form = new FormData();
      if (Platform.OS === "web") {
        if (asset.file) {
          form.append("file", asset.file);
        } else {
          const resp = await fetch(asset.uri);
          const blob = await resp.blob();
          form.append("file", blob, "leaf.jpg");
        }
      } else {
        const file = new ExpoFile(asset.uri);
        form.append("file", file);
      }

      const r = await fetchWithTimeout(
        `${base}/predict`,
        {
          method: "POST",
          body : form
        }
      )

      const responseText = await r.text()

      let data;

      try {
        data = JSON.parse(responseText)
      } catch (error) {
        throw new Error(`Respons server tidak valid: ${responseText}`)
      }

      if(!r.ok) {
        throw new Error(
          data?.detail || `Server mengembalikan status ${r.status}`
        )
      }
      // data = await r.json();
      if(
        !data.label ||
        typeof data.confidence !== "number" ||
        !data.probabilities ||
        typeof data.probabilities !== "object"
      ) {
        throw new Error("Format respons server tidak valid");
      }
      setResult(data);

    } catch (e) {
      setError(
        e.name === "AbortError"
          ? "Server tidak merespons. Periksa alamat server dan koneksi WiFi."
          : e.message === "Network request failed"
          ? "Tidak bisa terhubung ke server. Pastikan HP dan laptop satu WiFi, dan alamat server benar."
          : e.message
      );
    } finally {
      setLoading(false);
    }
  };

  const takePhoto = async () => {
    try {
      setError(null);

      const perm = await ImagePicker.requestCameraPermissionsAsync();
      if (!perm.granted) return setError("Izin kamera ditolak. Aktifkan di pengaturan HP.");

      const res = await ImagePicker.launchCameraAsync({ quality: 0.7 });
      if (!res.canceled && res.assets?.length > 0) await predict(res.assets[0]);
    } catch (error) {
      setError("Gagal membuka kamera. Pastikan HP memiliki kamera dan izinnya diberikan.");
    }

  };

  const pickPhoto = async () => {
    try {
      const res = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ["images"],
        quality: 0.7,
      });
      if (!res.canceled && res.assets?.length > 0) await predict(res.assets[0]);
      
    } catch (error) {
      setError("Gagal membuka galeri. Pastikan HP memiliki galeri dan izinnya diberikan.");
    }
  };

  const info = result ? LABEL_INFO[result.label.toLowerCase()] || FALLBACK : null;
  const isNotCoffee = result?.is_coffee_leaf === false ||result?.label?.toLowerCase() === "not_coffee_leaf";

  return (
    <SafeAreaView style={s.safe}>
      <StatusBar style="dark" />
      <ScrollView contentContainerStyle={s.container}>
        <Text style={s.title}>Deteksi karat daun kopi</Text>
        <Text style={s.subtitle}>
          Foto satu daun kopi robusta, lalu lihat hasil pemeriksaannya.
        </Text>

        <View style={s.photoBox}>
          {photo ? (
            <Image source={{ uri: photo.uri }} style={s.photo} resizeMode="cover" />
          ) : (
            <Text style={s.placeholder}>
              Belum ada foto.{"\n"}Ambil foto atau pilih dari galeri.
            </Text>
          )}
          {loading && (
            <View style={s.overlay}>
              <ActivityIndicator size="large" color="#fff" />
              <Text style={s.overlayText}>Menganalisis daun...</Text>
            </View>
          )}
        </View>

        <View style={s.row}>
          <Pressable style={[s.btn, s.btnPrimary]} onPress={takePhoto} disabled={loading}>
            <Text style={s.btnPrimaryText}>Ambil foto</Text>
          </Pressable>
          <Pressable style={[s.btn, s.btnOutline]} onPress={pickPhoto} disabled={loading}>
            <Text style={s.btnOutlineText}>Pilih dari galeri</Text>
          </Pressable>
        </View>

        {error && (
          <View style={[s.card, { backgroundColor: "#FBEAEA" }]}>
            <Text style={[s.cardTitle, { color: "#9B2C2C" }]}>Gagal memproses</Text>
            <Text style={s.cardNote}>{error}</Text>
          </View>
        )}

        {result && info && (
          <View style={[s.card, { backgroundColor: info.bg }]}>
            <Text style={[s.cardTitle, { color: info.color }]}>{info.title}</Text>

            {!isNotCoffee && (
              <Text style={[s.confidence, { color: info.color }]}>
                {(result.confidence * 100).toFixed(1)}%
                <Text style={s.confidenceLabel}> tingkat keyakinan</Text>
              </Text>
            )}

            <Text style={s.cardNote}>
              {isNotCoffee && result.message ? result.message : info.note}
            </Text>

            {!isNotCoffee && result.uncertain && (
              <Text style={s.warn}>
                Keyakinan model rendah. Coba foto ulang dengan cahaya cukup dan daun memenuhi bingkai.
              </Text>
            )}

            {!isNotCoffee && Object.keys(result.probabilities).length > 0 && (
              <View style={s.probs}>
                {Object.entries(result.probabilities).map(([k, v]) => (
                  <View key={k} style={s.probRow}>
                    <Text style={s.probName}>{k}</Text>
                    <View style={s.barBg}>
                      <View style={[s.barFill, { width: `${v * 100}%`, backgroundColor: info.color }]} />
                    </View>
                    <Text style={s.probVal}>{(v * 100).toFixed(1)}%</Text>
                  </View>
                ))}
              </View>
            )}
          </View>
        )}

        <Pressable onPress={() => setShowSettings((v) => !v)} style={s.settingsToggle}>
          <Text style={s.settingsToggleText}>
            {showSettings ? "Tutup pengaturan server" : "Pengaturan server"}
          </Text>
        </Pressable>

        {showSettings && (
          <View style={s.settings}>
            <Text style={s.label}>Alamat server</Text>
            <TextInput
              style={s.input}
              value={apiUrl}
              onChangeText={setApiUrl}
              autoCapitalize="none"
              autoCorrect={false}
              keyboardType="url"
              placeholder="http://192.168.1.10:8000"
            />
            <Pressable style={[s.btn, s.btnOutline, { marginTop: 8 }]} onPress={checkServer}>
              <Text style={s.btnOutlineText}>Tes koneksi</Text>
            </Pressable>
            {serverStatus && <Text style={s.status}>{serverStatus}</Text>}
          </View>
        )}

        <Text style={s.disclaimer}>
          Hasil ini bantuan awal dari model AI, bukan diagnosis pasti. Konfirmasi ke penyuluh
          pertanian untuk keputusan perawatan.
        </Text>
      </ScrollView>
    </SafeAreaView>
  );
}

const GREEN = "#1F3D2B";

const s = StyleSheet.create({
  safe: {
    flex: 1,
    backgroundColor: "#F2F4EF",
    paddingTop: Platform.OS === "android" ? RNStatusBar.currentHeight : 0,
  },
  container: { padding: 20, paddingBottom: 40 },
  title: { fontSize: 26, fontWeight: "700", color: GREEN, marginTop: 8 },
  subtitle: { fontSize: 15, color: "#4F5B52", marginTop: 6, marginBottom: 18, lineHeight: 21 },

  photoBox: {
    height: 280, borderRadius: 14, backgroundColor: "#E1E6DD",
    justifyContent: "center", alignItems: "center", overflow: "hidden",
  },
  photo: { width: "100%", height: "100%" },
  placeholder: { color: "#6A766C", textAlign: "center", lineHeight: 22 },
  overlay: {
    ...StyleSheet.absoluteFillObject, backgroundColor: "rgba(31,61,43,0.65)",
    justifyContent: "center", alignItems: "center",
  },
  overlayText: { color: "#fff", marginTop: 10, fontSize: 15 },

  row: { flexDirection: "row", gap: 10, marginTop: 14 },
  btn: { flex: 1, paddingVertical: 14, borderRadius: 10, alignItems: "center" },
  btnPrimary: { backgroundColor: GREEN },
  btnPrimaryText: { color: "#fff", fontWeight: "600", fontSize: 15 },
  btnOutline: { borderWidth: 1.5, borderColor: GREEN },
  btnOutlineText: { color: GREEN, fontWeight: "600", fontSize: 15 },

  card: { marginTop: 18, padding: 18, borderRadius: 14 },
  cardTitle: { fontSize: 20, fontWeight: "700" },
  confidence: { fontSize: 32, fontWeight: "700", marginTop: 6 },
  confidenceLabel: { fontSize: 14, fontWeight: "400" },
  cardNote: { fontSize: 14.5, color: "#33403A", marginTop: 8, lineHeight: 21 },
  warn: {
    marginTop: 12, padding: 10, borderRadius: 8, backgroundColor: "#FFF4D6",
    color: "#6B5200", fontSize: 13.5, lineHeight: 19,
  },

  probs: { marginTop: 16, gap: 8 },
  probRow: { flexDirection: "row", alignItems: "center", gap: 8 },
  probName: { width: 84, fontSize: 13, color: "#33403A" },
  barBg: { flex: 1, height: 8, borderRadius: 4, backgroundColor: "rgba(0,0,0,0.08)", overflow: "hidden" },
  barFill: { height: 8, borderRadius: 4 },
  probVal: { width: 52, textAlign: "right", fontSize: 13, color: "#33403A" },

  settingsToggle: { marginTop: 24, alignSelf: "flex-start" },
  settingsToggleText: { color: GREEN, textDecorationLine: "underline", fontSize: 14 },
  settings: { marginTop: 10, padding: 14, borderRadius: 10, backgroundColor: "#E7EBE3" },
  label: { fontSize: 13, color: "#4F5B52", marginBottom: 6 },
  input: {
    backgroundColor: "#fff", borderRadius: 8, padding: 12, fontSize: 15,
    borderWidth: 1, borderColor: "#C9D1C4",
  },
  status: { marginTop: 8, fontSize: 14, color: "#33403A" },

  disclaimer: { marginTop: 26, fontSize: 12.5, color: "#6A766C", lineHeight: 18 },
});

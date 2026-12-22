
import numpy as np



# INI INPUT (ubah parameter start point dan angle camera di sini)

# Posisi awal kamera (meter). Target Horizontal 0, Vertikal 0, jarak 0.6
Horizontal = 0.10 # negatif ke kiri
Vertikal = 0.05 # negatif atas
JARAK = 0.80

# Arah awal kamera (dalam derajat). Targetnya semua 0
Pitch = 5.0 #positif ke atas
Yaw = -5.0 #positif menoleh ke Horizontal
Roll = 30.0

NOISE_PIKSEL = 0.0 #noise kamera
GAIN = 1.0 #lambda: se-agresif apa koreksinya
JARAK_TEBAKAN = 0.6 #tebakan jarak pertama dalam meter


# Parameter sistem (sama kek di config.py)

FOKUS = 600.0 # panjang fokus kamera (piksel)
TENGAH_X, TENGAH_Y = 320.0, 240.0 # titik tengah layar (piksel)
LEBAR, TINGGI = 640, 480 # ukuran layar (piksel)
JARAK_TUJUAN = 0.6 # meter
DT = 0.02 # lama satu langkah (detik)
LANGKAH_MAKS = 500 # 500 x 0.02 = 10 detik
V_MAKS = 0.5 # batas kecepatan geser (m/s)
W_MAKS = 1.0 # batas kecepatan putar (rad/s)

# Posisi 4 sudut target (meter)
TARGET = np.array([
    [-0.1, -0.1, 0.0],
    [ 0.1, -0.1, 0.0],
    [ 0.1,  0.1, 0.0],
    [-0.1,  0.1, 0.0],
])



def lihat_titik(posisi, arah):
    """Kamera melihat 4 titik. Hasil: x, y di layar dan jarak asli tiap titik."""
    titik = (TARGET - posisi) @ arah      # posisi titik dilihat dari kamera
    Z = titik[:, 2]
    x = titik[:, 0] / Z                   # makin jauh, makin dekat ke tengah
    y = titik[:, 1] / Z
    return x, y, Z


def rotasi(wx, wy, wz):
    """Matriks putaran sebesar vektor sudut [wx, wy, wz] (radian)."""
    sudut = np.sqrt(wx**2 + wy**2 + wz**2)
    if sudut < 1e-12:
        return np.eye(3)
    a, b, c = wx / sudut, wy / sudut, wz / sudut
    S = np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])
    return np.eye(3) + np.sin(sudut) * S + (1 - np.cos(sudut)) * S @ S


def matriks_L(x, y, Z):
    """Matriks 8x6: penerjemah gerak kamera menjadi gerak titik di layar."""
    L = np.zeros((8, 6))
    for i in range(4):
        #                vx         vy     vz           wx            wy               wz
        L[2*i]     = [-1 / Z[i],      0, x[i] / Z[i], x[i] * y[i], -(1 + x[i]**2),  y[i]]
        L[2*i + 1] = [     0, -1 / Z[i], y[i] / Z[i], 1 + y[i]**2, -x[i] * y[i],   -x[i]]
    return L


# SETUP sesuai input

# Letakkan kamera di posisi dan arah awal
posisi = np.array([Horizontal, Vertikal, -JARAK])
arah = (rotasi(0, 0, np.radians(Roll))
        @ rotasi(0, np.radians(Yaw), 0)
        @ rotasi(np.radians(Pitch), 0, 0))

# "Foto contoh": posisi titik kalau kamera sudah tepat di tujuan
x_tujuan, y_tujuan, Z_tujuan = lihat_titik(np.array([0, 0, -JARAK_TUJUAN]), np.eye(3))
L_tujuan = matriks_L(x_tujuan, y_tujuan, Z_tujuan)

# Penebak jarak (EKF). Yang ditebak untuk tiap titik: x, y, dan 1/jarak
tebakan = np.zeros((4, 3))
keraguan = np.zeros((4, 3, 3))
R_layar = np.diag([(5 / FOKUS)**2, (5 / FOKUS)**2])                    # ragu pada layar
Q_model = np.diag([(0.2 / FOKUS)**2, (0.2 / FOKUS)**2, 0.002**2])      # ragu pada rumus

acak = np.random.default_rng(0)
lintasan = 0.0
jumlah_pas = 0           # berapa langkah berturut-turut error < 2 piksel
hasil = "GAGAL, waktu 10 detik habis"

# Pastikan target terlihat sejak awal
x, y, Z_asli = lihat_titik(posisi, arah)
u = FOKUS * x + TENGAH_X
v = FOKUS * y + TENGAH_Y
if min(Z_asli) <= 0.05 or min(u) < 0 or max(u) > LEBAR or min(v) < 0 or max(v) > TINGGI:
    raise SystemExit("Target tidak terlihat dari posisi awal ini. Kecilkan geseran atau sudutnya.")


# LOOP SIMULASI  SELESAI
print("waktu(s)  error(px)  jarak asli(m)  jarak tebakan(m)  maju/mundur(m/s)  putar(rad/s)")

for langkah in range(1, LANGKAH_MAKS + 1):

    # ----- 5a. LIHAT: baca posisi 4 titik di layar ---------------------------
    x, y, Z_asli = lihat_titik(posisi, arah)      # Z_asli TIDAK dipakai controller
    noise = acak.normal(0, NOISE_PIKSEL, 8) / FOKUS
    x = x + noise[0::2]
    y = y + noise[1::2]

    # ----- 5b. TEBAK JARAK dari gerak titik (EKF) ----------------------------
    for i in range(4):
        if langkah == 1:
            # Langkah pertama: pakai tebakan awal
            zeta = 1 / JARAK_TEBAKAN
            tebakan[i] = [x[i], y[i], zeta]
            keraguan[i] = np.diag([R_layar[0, 0], R_layar[1, 1], zeta**2])
        else:
            a, b, zeta = tebakan[i]               # a = x lama, b = y lama

            # Prediksi: dengan gerak tadi, titik seharusnya pindah ke mana?
            laju = np.array([
                (a * vz - vx) * zeta + a * b * wx - (1 + a**2) * wy + b * wz,
                (b * vz - vy) * zeta + (1 + b**2) * wx - a * b * wy - a * wz,
                vz * zeta**2 + (b * wx - a * wy) * zeta,
            ])
            prediksi = tebakan[i] + DT * laju

            # Keraguan ikut berubah (J = turunan "laju" terhadap a, b, zeta)
            J = np.array([
                [vz * zeta + b * wx - 2 * a * wy, a * wx + wz, a * vz - vx],
                [-b * wy - wz, vz * zeta + 2 * b * wx - a * wy, b * vz - vy],
                [-wy * zeta, wx * zeta, 2 * vz * zeta + b * wx - a * wy],
            ])
            F = np.eye(3) + DT * J
            P = F @ keraguan[i] @ F.T + Q_model

            # Bandingkan dengan yang terlihat, lalu perbaiki tebakan
            selisih = np.array([x[i], y[i]]) - prediksi[0:2]
            K = P[:, 0:2] @ np.linalg.inv(P[0:2, 0:2] + R_layar)
            tebakan[i] = prediksi + K @ selisih
            tebakan[i, 2] = np.clip(tebakan[i, 2], 0.1, 10.0)
            P = P - K @ P[0:2, :]
            keraguan[i] = (P + P.T) / 2

    Z_tebakan = 1 / tebakan[:, 2]

    # HITUNG SELISIH GAMBAR
    error = np.zeros(8)
    error[0::2] = x - x_tujuan        # urutan: x1, y1, x2, y2, ...
    error[1::2] = y - y_tujuan

    # RATA-RATAKAN MATRIKS sekarang dan tujuan
    L_sekarang = matriks_L(x, y, Z_tebakan)
    L = (L_sekarang + L_tujuan) / 2

    # HITUNG PERINTAH GERAK: v = -gain * pinv(L) * error
    perintah = -GAIN * np.linalg.pinv(L) @ error

    # KECILKAN kalau melebihi batas (arah gerak tetap)
    laju_geser = np.linalg.norm(perintah[0:3])
    laju_putar = np.linalg.norm(perintah[3:6])
    faktor = 1.0
    if laju_geser > V_MAKS:
        faktor = min(faktor, V_MAKS / laju_geser)
    if laju_putar > W_MAKS:
        faktor = min(faktor, W_MAKS / laju_putar)
    perintah = faktor * perintah
    vx, vy, vz, wx, wy, wz = perintah

    # GERAKKAN KAMERA selama 0.02 detik (simulator)
    arah_baru = arah @ rotasi(wx * DT, wy * DT, wz * DT)
    geser = (arah + arah_baru) / 2 @ np.array([vx, vy, vz]) * DT
    posisi = posisi + geser
    arah = arah_baru
    lintasan = lintasan + np.linalg.norm(geser)

    # CEK: sudah sampai atau gagal?
    x, y, Z_asli = lihat_titik(posisi, arah)
    u = FOKUS * x + TENGAH_X          # ubah ke piksel
    v = FOKUS * y + TENGAH_Y
    beda_u = FOKUS * (x - x_tujuan)
    beda_v = FOKUS * (y - y_tujuan)
    error_px = np.sqrt(np.mean(beda_u**2 + beda_v**2))

    if error_px < 2.0:
        jumlah_pas = jumlah_pas + 1
    else:
        jumlah_pas = 0

    selesai = True
    if min(Z_asli) <= 0.05:
        hasil = "GAGAL, kamera menabrak target"
    elif min(u) < 0 or max(u) > LEBAR or min(v) < 0 or max(v) > TINGGI:
        hasil = "GAGAL, target keluar dari layar"
    elif jumlah_pas >= 5:
        hasil = "BERHASIL sampai tujuan"
    else:
        selesai = False

    # Tampilkan langkah pertama, lalu tiap 0,5 detik
    if langkah == 1 or langkah % 25 == 0 or selesai:
        print(f"{langkah * DT:7.2f} {error_px:10.1f} {np.mean(Z_asli):13.2f}"
              f" {np.mean(Z_tebakan):16.2f} {vz:17.2f} {wz:14.2f}")

    if selesai:
        break

# HASIL
print()
print("Hasil           :", hasil)
print("Waktu           :", round(langkah * DT, 2), "detik")
print("Error akhir     :", round(error_px, 2), "piksel")
print("Panjang lintasan:", round(lintasan, 2), "meter")

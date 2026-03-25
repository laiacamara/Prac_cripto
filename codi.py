import os
import sys
import json
import math
import time
import random
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from scipy import stats


# ══════════════════════════════════════════════════════════════════════
#  CONSTANTS AES
# ══════════════════════════════════════════════════════════════════════

# S-Box: taula de substitució no lineal de 256 entrades (FIPS 197, Fig. 7)
# Cada byte de l'estat es substitueix pel valor en la posició corresponent.
SBOX = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5,
    0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0,
    0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc,
    0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a,
    0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0,
    0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b,
    0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85,
    0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5,
    0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17,
    0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88,
    0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c,
    0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9,
    0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6,
    0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e,
    0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94,
    0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68,
    0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
]

# S-Box inversa: calculada automàticament a partir de la SBOX directa.
# INV_SBOX[SBOX[i]] == i per a tot i en [0, 255].
INV_SBOX = [0] * 256
for _i, _v in enumerate(SBOX):
    INV_SBOX[_v] = _i

# Constants de ronda (RCON): usades al Key Schedule per evitar simetries.
# RCON[i] = 2^i en GF(2^8), per a i = 0..9.
RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36]


# ══════════════════════════════════════════════════════════════════════
#  ARITMÈTICA EN GF(2⁸)
# ══════════════════════════════════════════════════════════════════════

def xtime(a: int) -> int:
    """
    Multiplicació per 2 en GF(2⁸).

    Equival a un desplaçament a l'esquerra d'un bit. Si el bit més
    significatiu era 1, es fa XOR amb el polinomi reductor 0x1B
    (x⁸ + x⁴ + x³ + x + 1) per mantenir el resultat en 8 bits.
    """
    resultat = (a << 1) & 0xFF
    if a & 0x80:
        resultat ^= 0x1B
    return resultat


def gmul(a: int, b: int) -> int:
    """
    Multiplicació general en GF(2⁸) mitjançant l'algorisme
    de multiplicació russa (Russian peasant multiplication).

    Per a cada bit de 'b', si és 1, s'acumula 'a' al resultat
    (XOR). Després es dobla 'a' (xtime) i es desplaça 'b'.
    """
    p = 0
    for _ in range(8):
        if b & 1:          # si el bit baix de b és 1, acumula a
            p ^= a
        hi = a & 0x80      # guardem el bit alt de a
        a = (a << 1) & 0xFF
        if hi:             # si hi havia bit alt, reduïm pel polinomi
            a ^= 0x1B
        b >>= 1
    return p


# ══════════════════════════════════════════════════════════════════════
#  KEY SCHEDULE (expansió de clau)
# ══════════════════════════════════════════════════════════════════════

def key_expansion(key: bytes) -> list:
    """
    Genera les 11 round keys a partir de la clau original de 128 bits.

    La clau s'expandeix en 44 paraules (words) de 4 bytes cadascuna.
    Cada grup de 4 paraules consecutives forma una round key (4×4 bytes).

    Per a les paraules en posicions múltiples de 4, s'aplica:
      1. RotWord  — rotació cíclica esquerra d'un byte
      2. SubWord  — substitució de cada byte amb la S-Box
      3. XOR amb la constant de ronda (RCON)

    Retorna: llista de 11 matrius 4×4, una per cada ronda (0..10).
    """
    assert len(key) == 16, "La clau ha de tenir exactament 16 bytes (128 bits)"

    # Inicialitzem amb les 4 primeres paraules (la clau original)
    w = [list(key[4 * i: 4 * i + 4]) for i in range(4)]

    for i in range(4, 44):
        temp = w[i - 1][:]
        if i % 4 == 0:
            temp = temp[1:] + temp[:1]              # RotWord
            temp = [SBOX[b] for b in temp]          # SubWord
            temp[0] ^= RCON[i // 4 - 1]            # XOR amb RCON
        w.append([w[i - 4][j] ^ temp[j] for j in range(4)])

    # Convertim les 44 paraules en 11 round keys (matrius 4×4, per columnes)
    return [
        [[w[r * 4 + col][row] for col in range(4)] for row in range(4)]
        for r in range(11)
    ]


# ══════════════════════════════════════════════════════════════════════
#  LES 4 OPERACIONS AES (xifratge)
# ══════════════════════════════════════════════════════════════════════

def add_round_key(state: list, rk: list) -> list:
    """
    AddRoundKey: combina l'estat actual amb la round key per XOR.

    Cada byte de l'estat es fa XOR amb el byte corresponent de la
    round key. Com que XOR és la seva pròpia inversa, aquesta mateixa
    operació s'utilitza igual per xifrar i per desxifrar.
    """
    return [[state[r][c] ^ rk[r][c] for c in range(4)] for r in range(4)]


def sub_bytes(state: list) -> list:
    """
    SubBytes: substitució no lineal byte a byte usant la S-Box.

    Cada byte de l'estat es substitueix per un altre valor de la taula
    SBOX. Aquesta operació aporta la propietat de confusió al xifratge,
    fent que la relació entre clau i text xifrat sigui complexa.
    """
    return [[SBOX[state[r][c]] for c in range(4)] for r in range(4)]


def shift_rows(state: list) -> list:
    """
    ShiftRows: rotació cíclica cap a l'esquerra de cada fila.

      Fila 0 → sense desplaçament  (0 posicions)
      Fila 1 → desplaçament esquerra 1 posició
      Fila 2 → desplaçament esquerra 2 posicions
      Fila 3 → desplaçament esquerra 3 posicions

    Aquesta operació garanteix que, al llarg de les rondes, els bytes
    de cada columna provinguin de les quatre files originals, assegurant
    la difusió entre les files de la matriu d'estat.
    """
    return [state[r][r:] + state[r][:r] for r in range(4)]


def mix_columns(state: list) -> list:
    """
    MixColumns: multiplicació de cada columna per la matriu fixa en GF(2⁸).

    La matriu de transformació és:
        ┌ 2  3  1  1 ┐
        │ 1  2  3  1 │
        │ 1  1  2  3 │
        └ 3  1  1  2 ┘

    Les multiplicacions es realitzen en GF(2⁸) usant gmul().
    Cada columna es tracta de forma independent. Aquesta operació
    barreja els quatre bytes de cada columna, proporcionant difusió
    entre les files i columnes de la matriu d'estat.
    """
    ns = [[0] * 4 for _ in range(4)]
    for c in range(4):
        col = [state[r][c] for r in range(4)]
        ns[0][c] = gmul(2, col[0]) ^ gmul(3, col[1]) ^ col[2]           ^ col[3]
        ns[1][c] = col[0]          ^ gmul(2, col[1]) ^ gmul(3, col[2])  ^ col[3]
        ns[2][c] = col[0]          ^ col[1]          ^ gmul(2, col[2])  ^ gmul(3, col[3])
        ns[3][c] = gmul(3, col[0]) ^ col[1]          ^ col[2]           ^ gmul(2, col[3])
    return ns


# ══════════════════════════════════════════════════════════════════════
#  LES 3 OPERACIONS AES INVERSES (desxifratge)
# ══════════════════════════════════════════════════════════════════════

def inv_sub_bytes(state: list) -> list:
    """
    InvSubBytes: substitució inversa usant la S-Box inversa (INV_SBOX).

    Invers exacte de sub_bytes: INV_SBOX[SBOX[b]] == b per a tot b.
    """
    return [[INV_SBOX[state[r][c]] for c in range(4)] for r in range(4)]


def inv_shift_rows(state: list) -> list:
    """
    InvShiftRows: rotació cíclica cap a la DRETA de cada fila.

    Invers de shift_rows: desplaça la fila r exactament r posicions
    cap a la dreta (equivalent a 4-r posicions cap a l'esquerra).

      Fila 0 → sense desplaçament
      Fila 1 → desplaçament dreta 1 posició
      Fila 2 → desplaçament dreta 2 posicions
      Fila 3 → desplaçament dreta 3 posicions
    """
    return [state[r][-r:] + state[r][:-r] if r > 0 else state[r][:] for r in range(4)]


def inv_mix_columns(state: list) -> list:
    """
    InvMixColumns: multiplicació per la matriu inversa en GF(2⁸).

    La matriu inversa de transformació és:
        ┌ 14  11  13   9 ┐
        │  9  14  11  13 │
        │ 13   9  14  11 │
        └ 11  13   9  14 ┘

    Els coeficients 9, 11, 13 i 14 es calculen en GF(2⁸) amb gmul().
    """
    ns = [[0] * 4 for _ in range(4)]
    for c in range(4):
        col = [state[r][c] for r in range(4)]
        ns[0][c] = gmul(14, col[0]) ^ gmul(11, col[1]) ^ gmul(13, col[2]) ^ gmul(9,  col[3])
        ns[1][c] = gmul(9,  col[0]) ^ gmul(14, col[1]) ^ gmul(11, col[2]) ^ gmul(13, col[3])
        ns[2][c] = gmul(13, col[0]) ^ gmul(9,  col[1]) ^ gmul(14, col[2]) ^ gmul(11, col[3])
        ns[3][c] = gmul(11, col[0]) ^ gmul(13, col[1]) ^ gmul(9,  col[2]) ^ gmul(14, col[3])
    return ns


# ══════════════════════════════════════════════════════════════════════
#  FUNCIONS AUXILIARS
# ══════════════════════════════════════════════════════════════════════

def bytes_to_state(data: bytes) -> list:
    """
    Converteix 16 bytes en una matriu d'estat 4×4.

    AES omple la matriu per columnes:
      byte 0 → [fila 0, col 0]
      byte 1 → [fila 1, col 0]
      byte 2 → [fila 2, col 0]
      byte 3 → [fila 3, col 0]
      byte 4 → [fila 0, col 1]  ...etc.
    """
    return [[data[r + 4 * c] for c in range(4)] for r in range(4)]


def state_to_bytes(state: list) -> bytes:
    """
    Converteix la matriu d'estat 4×4 de tornada a 16 bytes (per columnes).
    Operació inversa de bytes_to_state.
    """
    return bytes(state[r][c] for c in range(4) for r in range(4))


def print_state(label: str, state: list):
    """Mostra una matriu d'estat 4×4 en hexadecimal de forma llegible."""
    print(f"  {label}:")
    for row in state:
        print("   ", " ".join(f"{b:02x}" for b in row))


def hamming_distance(b1: bytes, b2: bytes) -> int:
    """
    Calcula la distància de Hamming entre dos blocs de bytes.
    Retorna el nombre total de bits que difereixen entre b1 i b2.
    """
    dist = 0
    for x, y in zip(b1, b2):
        diff = x ^ y
        dist += bin(diff).count('1')
    return dist


# ══════════════════════════════════════════════════════════════════════
#  AES-128: XIFRATGE I DESXIFRATGE
# ══════════════════════════════════════════════════════════════════════

def aes_encrypt(plaintext: bytes, key: bytes, verbose: bool = False) -> bytes:
    """
    Xifra un bloc de 16 bytes amb AES-128 en mode ECB.

    Estructura de les rondes:
      Ronda 0    : AddRoundKey (amb la clau original k₀)
      Rondes 1-9 : SubBytes → ShiftRows → MixColumns → AddRoundKey
      Ronda 10   : SubBytes → ShiftRows → AddRoundKey (sense MixColumns)

    Args:
        plaintext : 16 bytes de text en clar
        key       : 16 bytes de clau (128 bits)
        verbose   : si True, imprimeix l'estat intern de la primera ronda

    Returns:
        16 bytes de text xifrat
    """
    assert len(plaintext) == 16 and len(key) == 16

    rks = key_expansion(key)
    state = bytes_to_state(plaintext)

    if verbose:
        print("=" * 52)
        print("  INICI DEL XIFRAT AES-128")
        print("=" * 52)
        print(f"\n  Plaintext (hex) : {plaintext.hex()}")
        print(f"  Clau (hex)      : {key.hex()}")
        print_state("\n  Estat inicial", state)

    # ── Ronda 0: AddRoundKey inicial ──────────────────────────
    state = add_round_key(state, rks[0])
    if verbose:
        print("\n  ── Ronda 0: AddRoundKey ──")
        print_state("  Resultat", state)

    # ── Rondes 1..9: les quatre operacions completes ──────────
    for rnd in range(1, 10):
        if verbose:
            print(f"\n  ── Ronda {rnd} ──")

        entrada = [row[:] for row in state]
        state = sub_bytes(state)
        if verbose and rnd == 1:
            print_state("  [SubBytes]  entrada", entrada)
            print_state("  [SubBytes]  sortida", state)

        entrada = [row[:] for row in state]
        state = shift_rows(state)
        if verbose and rnd == 1:
            print_state("  [ShiftRows] entrada", entrada)
            print_state("  [ShiftRows] sortida", state)

        entrada = [row[:] for row in state]
        state = mix_columns(state)
        if verbose and rnd == 1:
            print_state("  [MixCols]   entrada", entrada)
            print_state("  [MixCols]   sortida", state)

        entrada = [row[:] for row in state]
        state = add_round_key(state, rks[rnd])
        if verbose and rnd == 1:
            print_state("  [AddRndKey] entrada", entrada)
            print_state("  [AddRndKey] sortida", state)

    # ── Ronda 10 (final): sense MixColumns ────────────────────
    if verbose:
        print("\n  ── Ronda 10 (final, sense MixColumns) ──")
    state = sub_bytes(state)
    state = shift_rows(state)
    state = add_round_key(state, rks[10])

    ct = state_to_bytes(state)
    if verbose:
        print(f"\n  Text xifrat (hex): {ct.hex()}")
        print("=" * 52)
    return ct


def aes_decrypt(ciphertext: bytes, key: bytes) -> bytes:
    """
    Desxifra un bloc de 16 bytes amb AES-128 en mode ECB.

    Les operacions inverses s'apliquen en ordre invers al xifratge:
      Ronda 10 inv : AddRoundKey → InvShiftRows → InvSubBytes
      Rondes 9-1   : AddRoundKey → InvMixColumns → InvShiftRows → InvSubBytes
      Ronda 0      : AddRoundKey (amb la clau original k₀)

    Args:
        ciphertext : 16 bytes de text xifrat
        key        : 16 bytes de clau (128 bits), idèntica a la del xifratge

    Returns:
        16 bytes de text en clar original
    """
    assert len(ciphertext) == 16 and len(key) == 16

    rks = key_expansion(key)
    state = bytes_to_state(ciphertext)

    # ── Ronda 10 inversa ──────────────────────────────────────
    state = add_round_key(state, rks[10])
    state = inv_shift_rows(state)
    state = inv_sub_bytes(state)

    # ── Rondes 9..1 inverses ──────────────────────────────────
    for rnd in range(9, 0, -1):
        state = add_round_key(state, rks[rnd])
        state = inv_mix_columns(state)
        state = inv_shift_rows(state)
        state = inv_sub_bytes(state)

    # ── Ronda 0 inversa ───────────────────────────────────────
    state = add_round_key(state, rks[0])

    return state_to_bytes(state)


# ══════════════════════════════════════════════════════════════════════
#
#  ACTIVITAT 1 — Xifratge AES-128 ECB
#
#  Objectiu: xifrar un bloc de 16 bytes que codifiqui els nostres noms
#  amb una clau de 128 bits i obtenir el text xifrat c.
#
# ══════════════════════════════════════════════════════════════════════

print("\n" + "╔" + "═" * 54 + "╗")
print("║" + "  ACTIVITAT 1 — Xifratge AES-128 ECB".center(54) + "║")
print("╚" + "═" * 54 + "╝")

# Missatge de 16 bytes que codifica els nostres noms (truncat a 16 bytes)
nom_str   = "Laia Camara i Laia Alcalde"
plaintext = nom_str.encode("utf-8")[:16].ljust(16, b'\x00')

# Clau aleatòria de 128 bits (fixada per reproducibilitat)
# Per generar una clau nova cada execució: key = os.urandom(16)
key = bytes.fromhex("a3f1c2d4e5b6079812345678abcdef01")

print(f"\n  Missatge (text) : {plaintext.decode('utf-8', errors='replace')!r}")
print(f"  Missatge (hex)  : {plaintext.hex()}")
print(f"  Clau (hex)      : {key.hex()}")

# Mostrem les matrius d'estat inicials (els 16 bytes com a matriu 4×4)
print_state("\n  Matriu d'estat del missatge m", bytes_to_state(plaintext))
print_state("\n  Matriu d'estat de la clau k",  bytes_to_state(key))

# Xifratge amb mode verbose per veure l'estat intern de la primera ronda
m = plaintext
c = aes_encrypt(m, key, verbose=True)

print(f"\n  ✓ Text xifrat c (hex): {c.hex()}")


# ══════════════════════════════════════════════════════════════════════
#
#  ACTIVITAT 2 — Desxifrat i verificació
#
#  Objectiu: demostrar que desxifrar c amb la mateixa clau k retorna
#  el plaintext original m, verificant la correcció de la implementació.
#
#  Nota: el desxifrat s'ha implementat amb les operacions inverses
#  d'AES (InvSubBytes, InvShiftRows, InvMixColumns) sense cap
#  llibreria externa.
#
# ══════════════════════════════════════════════════════════════════════

print("\n" + "╔" + "═" * 54 + "╗")
print("║" + "  ACTIVITAT 2 — Desxifrat i verificació".center(54) + "║")
print("╚" + "═" * 54 + "╝")

decrypted = aes_decrypt(c, key)

print(f"\n  Text xifrat (hex)      : {c.hex()}")
print(f"  Text desxifrat (hex)   : {decrypted.hex()}")
print(f"  Text desxifrat (text)  : {decrypted.decode('utf-8', errors='replace')!r}")
print(f"\n  Plaintext original (hex): {m.hex()}")
print(f"  Plaintext original (text): {m.decode('utf-8', errors='replace')!r}")

ok = decrypted == m
print(f"\n  Verificació: {'✓  CORRECTE — el desxifrat coincideix amb m' if ok else '✗  ERROR — els valors no coincideixen!'}")


# ══════════════════════════════════════════════════════════════════════
#
#  ACTIVITAT 3 — Efecte Allau (Avalanche Effect)
#
#  Objectiu: mesurar quantitativament l'efecte allau d'AES-128.
#  Es modifica exactament 1 bit del missatge original m per obtenir m',
#  es xifren ambdós missatges i es calcula la distància de Hamming
#  (nombre de bits que difereixen) entre c i c'.
#
#  Valor teòric esperat: ~64 bits (la meitat del bloc de 128 bits),
#  ja que AES ha de difondre el canvi d'un bit a aproximadament la
#  meitat dels bits del text xifrat.
#
# ══════════════════════════════════════════════════════════════════════

print("\n" + "╔" + "═" * 54 + "╗")
print("║" + "  ACTIVITAT 3 — Efecte Allau".center(54) + "║")
print("╚" + "═" * 54 + "╝")

N_EXPERIMENTS  = 100_000
BLOCK_BITS     = 128            # AES-128: bloc de 128 bits
TEORETIC_ESPERAT = BLOCK_BITS / 2  # valor teòric: 64 bits

print(f"\n  Missatge m  : {m.decode('utf-8', errors='replace')!r}  ({m.hex()})")
print(f"  Clau k      : {key.hex()}")
print(f"  Experiments : {N_EXPERIMENTS:,}")
print("\n  Executant experiments...", flush=True)

# Xifratge del missatge original (fix per a tots els experiments)
c_original = aes_encrypt(m, key)
msg_int    = int.from_bytes(m, 'big')
distances  = []

for _ in range(N_EXPERIMENTS):
    # Escollim un bit aleatori (0..127) i el flipem (canvi d'1 bit)
    bit      = random.randint(0, BLOCK_BITS - 1)
    m_prime  = (msg_int ^ (1 << bit)).to_bytes(16, 'big')
    c_prime  = aes_encrypt(m_prime, key)
    distances.append(hamming_distance(c_original, c_prime))

# Càlcul d'estadístiques
mean_dist = sum(distances) / len(distances)
variance  = sum((d - mean_dist) ** 2 for d in distances) / len(distances)
std_dev   = variance ** 0.5
min_dist  = min(distances)
max_dist  = max(distances)

print(f"\n  {'─' * 50}")
print(f"  RESULTATS")
print(f"  {'─' * 50}")
print(f"  Mitjana de bits modificats : {mean_dist:.4f}")
print(f"  Valor teòric esperat       : {TEORETIC_ESPERAT:.4f}  (128 / 2)")
print(f"  Diferència vs teòric       : {abs(mean_dist - TEORETIC_ESPERAT):.4f} bits")
print(f"  Desviació estàndard        : {std_dev:.4f}")
print(f"  Mínim observat             : {min_dist} bits")
print(f"  Màxim observat             : {max_dist} bits")
print(f"  {'─' * 50}")

# Guardem les dades per al gràfic
avalanche_data = {
    "distances": distances,
    "mean": mean_dist,
    "teoretic": TEORETIC_ESPERAT,
    "std": std_dev,
    "min": min_dist,
    "max": max_dist,
    "n": N_EXPERIMENTS,
}
with open("/tmp/avalanche_data.json", "w") as f:
    json.dump(avalanche_data, f)


# ══════════════════════════════════════════════════════════════════════
#
#  ACTIVITAT 4 — Anàlisi estadística del text xifrat
#
#  Objectiu: verificar empíricament que AES-128 produeix textos xifrats
#  estadísticament indistingibles de dades aleatòries, analitzant la
#  distribució de freqüències dels bytes individuals (valors 0..255).
#
#  Mètode:
#    1. Generem 100.000 blocs de text en clar aleatoris
#    2. Els xifrem tots amb la mateixa clau k
#    3. Analitzem la distribució dels bytes resultants:
#       · Histograma de freqüències
#       · Comparació amb distribució uniforme
#       · Test χ² per avaluar uniformitat estadística
#
# ══════════════════════════════════════════════════════════════════════

print("\n" + "╔" + "═" * 54 + "╗")
print("║" + "  ACTIVITAT 4 — Anàlisi estadística".center(54) + "║")
print("╚" + "═" * 54 + "╝")

N_BLOCKS     = 100_000
SEED         = 42
OUTPUT_PLOT  = "activitat4_analisi.png"

# ── Pas 1: generació i xifratge dels 100.000 blocs ───────────
print(f"\n  Generant i xifrant {N_BLOCKS:,} blocs aleatoris...")
rng = random.Random(SEED)  # llavor fixa per a reproductibilitat

t0 = time.time()
all_cipher_bytes = bytearray()

for i in range(N_BLOCKS):
    pt = bytes(rng.randint(0, 255) for _ in range(16))
    ct = aes_encrypt(pt, key)
    all_cipher_bytes.extend(ct)
    if (i + 1) % 10_000 == 0:
        print(f"  {i + 1:>7,} / {N_BLOCKS:,}  ({time.time() - t0:.1f}s)")

elapsed     = time.time() - t0
total_bytes = len(all_cipher_bytes)
print(f"\n  Fet! {total_bytes:,} bytes analitzats en {elapsed:.1f}s")

# ── Pas 2: càlcul de freqüències ─────────────────────────────
freq     = Counter(all_cipher_bytes)
counts   = np.array([freq[b] for b in range(256)], dtype=float)
expected = total_bytes / 256.0  # freqüència esperada si distribució uniforme

print(f"\n  Freqüència esperada (uniforme) : {expected:.1f}")
print(f"  Freqüència màxima observada    : {counts.max():.0f}  (byte {counts.argmax()})")
print(f"  Freqüència mínima observada    : {counts.min():.0f}  (byte {counts.argmin()})")
print(f"  Mitjana observada              : {counts.mean():.2f}")
print(f"  Desviació estàndard observada  : {counts.std():.2f}")
print(f"  Desviació estàndard esperada   : {math.sqrt(expected * (1 - 1/256)):.2f}")

# ── Pas 3: test χ² ────────────────────────────────────────────
# H₀: la distribució dels bytes és uniforme (χ² amb 255 graus de llibertat)
alpha         = 0.05
chi2_stat, p_value = stats.chisquare(counts)
chi2_critical = stats.chi2.ppf(1 - alpha, df=255)

print(f"\n  ── Test χ² (H₀: distribució uniforme) ──")
print(f"  Estadístic χ²          : {chi2_stat:.4f}")
print(f"  Valor crític (α=0.05)  : {chi2_critical:.4f}  (df=255)")
print(f"  p-valor                : {p_value:.6f}")
rebutja = p_value <= alpha
print(f"  Decisió: {'REBUTGEM H₀ ✗ — distribució no uniforme' if rebutja else 'NO rebutgem H₀ ✓ — compatible amb distribució uniforme'}")

# ── Pas 4: generació de gràfiques ────────────────────────────
BLUE  = '#1F4E79'
LBLUE = '#2E75B6'
RED   = '#C0392B'
GREEN = '#1E8449'
GRAY  = '#7F8C8D'

fig = plt.figure(figsize=(16, 12))
fig.patch.set_facecolor('#F8F9FA')
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)

# Gràfic 1: Histograma de freqüències (ocupa tota la fila superior)
ax1 = fig.add_subplot(gs[0, :])
ax1.set_facecolor('#FAFAFA')
ax1.bar(range(256), counts, color=LBLUE, alpha=0.75, width=1.0,
        label='Freqüència observada')
ax1.axhline(expected, color=RED, linewidth=2.0, linestyle='--',
            label=f'Freqüència esperada (uniforme) = {expected:.0f}')
ax1.axhline(expected + 3 * counts.std(), color=GRAY, linewidth=1.0,
            linestyle=':', alpha=0.7,
            label=f'±3σ  ({expected + 3*counts.std():.0f} / {expected - 3*counts.std():.0f})')
ax1.axhline(expected - 3 * counts.std(), color=GRAY, linewidth=1.0,
            linestyle=':', alpha=0.7)
ax1.set_xlabel('Valor del byte (0–255)', fontsize=12)
ax1.set_ylabel('Freqüència', fontsize=12)
ax1.set_title(
    f'Distribució de freqüències dels bytes del text xifrat\n'
    f'({N_BLOCKS:,} blocs × 16 bytes = {total_bytes:,} bytes)',
    fontsize=13, fontweight='bold', color=BLUE
)
ax1.set_xlim(-1, 256)
ax1.legend(fontsize=10)
ax1.grid(axis='y', alpha=0.3)

# Gràfic 2: Desviació relativa respecte la distribució uniforme
ax2 = fig.add_subplot(gs[1, 0])
ax2.set_facecolor('#FAFAFA')
deviations  = (counts - expected) / expected * 100
colors_dev  = [GREEN if abs(d) < 2 else RED for d in deviations]
ax2.bar(range(256), deviations, color=colors_dev, alpha=0.7, width=1.0)
ax2.axhline(0, color='black', linewidth=1.0)
sigma_pct = counts.std() / expected * 100
ax2.axhline( 3 * sigma_pct, color=GRAY, linewidth=1.0, linestyle=':', alpha=0.8,
             label=f'+3σ = {3*sigma_pct:.2f}%')
ax2.axhline(-3 * sigma_pct, color=GRAY, linewidth=1.0, linestyle=':', alpha=0.8,
             label=f'-3σ = {-3*sigma_pct:.2f}%')
ax2.set_xlabel('Valor del byte (0–255)', fontsize=11)
ax2.set_ylabel('Desviació respecte uniforme (%)', fontsize=11)
ax2.set_title('Desviació relativa de la distribució uniforme',
              fontsize=12, fontweight='bold', color=BLUE)
ax2.legend(fontsize=9)
ax2.grid(axis='y', alpha=0.3)

# Gràfic 3: Q-Q Plot de les freqüències (comprova normalitat)
ax3 = fig.add_subplot(gs[1, 1])
ax3.set_facecolor('#FAFAFA')
(osm, osr), (slope, intercept, r) = stats.probplot(counts, dist="norm")
ax3.scatter(osm, osr, color=LBLUE, alpha=0.5, s=12, label='Dades')
line_x = np.array([osm[0], osm[-1]])
ax3.plot(line_x, slope * line_x + intercept, color=RED, linewidth=2,
         label=f'Línia teòrica  (R²={r**2:.4f})')
ax3.set_xlabel('Quantils teòrics (normal)', fontsize=11)
ax3.set_ylabel('Freqüències observades', fontsize=11)
ax3.set_title('Q-Q Plot de les freqüències\n'
              '(les freqüències han de seguir una distribució normal)',
              fontsize=12, fontweight='bold', color=BLUE)
ax3.legend(fontsize=9)
ax3.grid(alpha=0.3)

# Anotació inferior amb el resultat del test χ²
chi2_text = (
    f"Test χ²:  estadístic = {chi2_stat:.2f},  df = 255,  "
    f"p-valor = {p_value:.4f}  →  "
    f"{'H₀ NO rebutjada ✓' if not rebutja else 'H₀ REBUTJADA ✗'}"
)
color_annot = GREEN if not rebutja else RED
fig.text(0.5, 0.01, chi2_text, ha='center', fontsize=11, color=color_annot,
         bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                   edgecolor=color_annot, alpha=0.9))

plt.savefig(OUTPUT_PLOT, dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print(f"\n  Gràfiques guardades a: {OUTPUT_PLOT}")

# ── Resum final ───────────────────────────────────────────────
print(f"\n  {'─' * 50}")
print(f"  RESUM ACTIVITAT 4")
print(f"  {'─' * 50}")
print(f"  Blocs xifrats          : {N_BLOCKS:,}")
print(f"  Bytes analitzats       : {total_bytes:,}")
print(f"  Valors únics observats : {len(freq)} / 256")
print(f"  Freqüència esperada    : {expected:.1f}")
print(f"  Freqüència màxima      : {counts.max():.0f}")
print(f"  Freqüència mínima      : {counts.min():.0f}")
print(f"  Desv. estàndard        : {counts.std():.2f}")
print(f"  χ² estadístic          : {chi2_stat:.4f}")
print(f"  χ² crític (α=0.05)     : {chi2_critical:.4f}")
print(f"  p-valor                : {p_value:.6f}")
print(f"  Conclusió              : {'Compatible amb distribució uniforme ✓' if not rebutja else 'NO compatible amb distribució uniforme ✗'}")
print(f"  {'─' * 50}")

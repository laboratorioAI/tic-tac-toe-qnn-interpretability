import torch

class TicTacToeConcepts:
    def __init__(self, device='cpu'):
        self.device = device

        self.concept_functions = {}

        # --- 0. CONCEPTOS ATOMICOS (Geometria Pura) ---
        # 50 posiciones exactas: 25 para X y 25 para O.
        for i in range(5):
            for j in range(5):
                # r=i, c=j evita el late-binding de Python dentro de lambdas.
                self.concept_functions[f"X en ({i},{j})"] = (
                    lambda x, r=i, c=j: (x[:, r, c] == 1).float()
                )
                self.concept_functions[f"O en ({i},{j})"] = (
                    lambda x, r=i, c=j: (x[:, r, c] == 2).float()
                )

        # Definicion de conceptos compuestos para Tic-Tac-Toe 5x5.
        # Nota: el orden es intencional y estable para mantener indices consistentes.
        self.concept_functions.update({
            # --- 1. ESTADOS DE VICTORIA (incluye diagonales) ---
            "Gana X (4 en línea)": lambda x: self.check_linea_completa(x, 1, 4),
            "Gana O (4 en línea)": lambda x: self.check_linea_completa(x, 2, 4),

            # --- 2. AMENAZAS DE 3 EN LINEA ---
            "Tres O en linea (Amenaza para X)": lambda x: self.check_linea_completa(x, 2, 3),
            "Tres X en linea (Amenaza para O)": lambda x: self.check_linea_completa(x, 1, 3),

            # --- 3. ESTADO DE EMPATE TECNICO ---
            "Empate (Tablero Lleno)": lambda x: (x != 0).all(dim=1).all(dim=1).float(),

            # --- 4. CONTROL DE CENTRO ---
            "Centro es X": lambda x: (x[:, 2, 2] == 1).float(),
            "Centro es O": lambda x: (x[:, 2, 2] == 2).float(),
            "Centro vacío": lambda x: (x[:, 2, 2] == 0).float(),

            # --- 5. CONTROL DE ESQUINAS ---
            # "Control Esquinas (X)": lambda x: self.check_esquinas(x, 1),
            # "Control Esquinas (O)": lambda x: self.check_esquinas(x, 2),
            # --- 5. DOS X'S U O'S SEGUIDAS ---
            # "Dos O en linea": lambda x: self.check_linea_completa(x, 2, 2),
            # "Dos X en linea": lambda x: self.check_linea_completa(x, 1, 2),

            # # --- 6. DOS FICHAS CON EXTREMOS LIBRES ---
            # "Dos O abiertas": lambda x: self.check_dos_abiertas(x, 2),
            # "Dos X abiertas": lambda x: self.check_dos_abiertas(x, 1),
            "Dos O en linea": lambda x: self.check_linea_completa(x, 2, 2),
            "Dos X en linea": lambda x: self.check_linea_completa(x, 1, 2),

            "Dos O abiertas al menos un lado": lambda x: self.check_dos_con_un_extremo_libre(x, 2),
            "Dos X abiertas al menos un lado": lambda x: self.check_dos_con_un_extremo_libre(x, 1),

            "Dos O abiertas ambos lados": lambda x: self.check_dos_abiertas(x, 2),
            "Dos X abiertas ambos lados": lambda x: self.check_dos_abiertas(x, 1),

            

        })

    def generar_ground_truth(self, tableros):
        """Genera la matriz de etiquetas reales."""
        if not torch.is_tensor(tableros):
            tableros = torch.as_tensor(tableros)

        if tableros.ndim == 1:
            if tableros.numel() != 25:
                raise ValueError(f"Un tablero plano debe tener 25 valores; llego {tableros.numel()}.")
            tableros = tableros.view(1, 5, 5)
        elif tableros.ndim == 2:
            if tuple(tableros.shape) == (5, 5):
                tableros = tableros.unsqueeze(0)
            elif tableros.shape[1] == 25:
                tableros = tableros.view(-1, 5, 5)
            else:
                raise ValueError(
                    "tableros 2D debe tener shape [5,5] o [B,25]; "
                    f"llego {tuple(tableros.shape)}."
                )
        elif tableros.ndim == 3:
            if tuple(tableros.shape[1:]) != (5, 5):
                raise ValueError(
                    "tableros 3D debe tener shape [B,5,5]; "
                    f"llego {tuple(tableros.shape)}."
                )
        else:
            raise ValueError(
                "tableros debe tener shape [25], [5,5], [B,25] o [B,5,5]; "
                f"llego {tuple(tableros.shape)}."
            )

        tableros = tableros.to(self.device)
        batch_size = tableros.shape[0]
        
        names = list(self.concept_functions.keys())
        ground_truth = torch.zeros(batch_size, len(names)).to(self.device)
        
        for i, name in enumerate(names):
            ground_truth[:, i] = self.concept_functions[name](tableros)
            
        return ground_truth, names

    def check_linea_completa(self, boards, player, length):

        mask = (boards == player).float().unsqueeze(1) # [B, 1, 5, 5]
        
        # Kernels para H, V, D1, D2
        k_h = torch.ones(1, 1, 1, length).to(self.device)
        k_v = torch.ones(1, 1, length, 1).to(self.device)
        k_d1 = torch.eye(length).view(1, 1, length, length).to(self.device)
        k_d2 = torch.flip(torch.eye(length), [0]).view(1, 1, length, length).to(self.device)

        # Aplicar escáner (convolución)
        # Usamos padding válido (0) porque solo queremos líneas que quepan dentro del 5x5
        h = torch.nn.functional.conv2d(mask, k_h, padding=0)
        v = torch.nn.functional.conv2d(mask, k_v, padding=0)
        d1 = torch.nn.functional.conv2d(mask, k_d1, padding=0)
        d2 = torch.nn.functional.conv2d(mask, k_d2, padding=0)

        # Check si alguna convolución dio el largo exacto
        res = (h == length).view(boards.size(0), -1).any(dim=1) | \
              (v == length).view(boards.size(0), -1).any(dim=1) | \
              (d1 == length).view(boards.size(0), -1).any(dim=1) | \
              (d2 == length).view(boards.size(0), -1).any(dim=1)
              
        return res.float()
    
    def _count_amenazas(self, boards, jugador, largo):
        """
        Cuenta cuántas amenazas diferentes tiene un jugador en el tablero.
        """
        mask = (boards == jugador).float().unsqueeze(1)
        k_h = torch.ones(1, 1, 1, largo).to(self.device)
        k_v = torch.ones(1, 1, largo, 1).to(self.device)
        k_d1 = torch.eye(largo).view(1, 1, largo, largo).to(self.device)
        k_d2 = torch.flip(torch.eye(largo), [0]).view(1, 1, largo, largo).to(self.device)

        h = torch.nn.functional.conv2d(mask, k_h, padding=0)
        v = torch.nn.functional.conv2d(mask, k_v, padding=0)
        d1 = torch.nn.functional.conv2d(mask, k_d1, padding=0)
        d2 = torch.nn.functional.conv2d(mask, k_d2, padding=0)

        # Sumamos todas las amenazas encontradas
        total_amenazas = (h == largo).float().view(boards.size(0), -1).sum(dim=1) + \
                         (v == largo).float().view(boards.size(0), -1).sum(dim=1) + \
                         (d1 == largo).float().view(boards.size(0), -1).sum(dim=1) + \
                         (d2 == largo).float().view(boards.size(0), -1).sum(dim=1)
        return total_amenazas
    def check_esquinas(self, boards, player):
        """Revisa si el jugador tiene ficha en alguna de las 4 esquinas."""
        c1 = (boards[:, 0, 0] == player)
        c2 = (boards[:, 0, 4] == player)
        c3 = (boards[:, 4, 0] == player)
        c4 = (boards[:, 4, 4] == player)
        return (c1 | c2 | c3 | c4).float()
    
    def check_dos_abiertas(self, boards, player):
        """
        Detecta patrones 0-P-P-0 en horizontal, vertical y diagonales.
        Ejemplo: 0 X X 0
        """
        boards = boards.to(self.device)
        batch_size = boards.size(0)
        res = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

        directions = [
            (0, 1),    # horizontal
            (1, 0),    # vertical
            (1, 1),    # diagonal principal
            (1, -1),   # diagonal secundaria
        ]

        for dr, dc in directions:
            for r in range(5):
                for c in range(5):
                    r_before = r - dr
                    c_before = c - dc
                    r0 = r
                    c0 = c
                    r1 = r + dr
                    c1 = c + dc
                    r_after = r + 2 * dr
                    c_after = c + 2 * dc

                    if not (
                        0 <= r_before < 5 and 0 <= c_before < 5 and
                        0 <= r0 < 5 and 0 <= c0 < 5 and
                        0 <= r1 < 5 and 0 <= c1 < 5 and
                        0 <= r_after < 5 and 0 <= c_after < 5
                    ):
                        continue

                    pattern = (
                        (boards[:, r_before, c_before] == 0) &
                        (boards[:, r0, c0] == player) &
                        (boards[:, r1, c1] == player) &
                        (boards[:, r_after, c_after] == 0)
                    )

                    res |= pattern

        return res.float()
    
    def check_dos_con_un_extremo_libre(self, boards, player):
        """
        Detecta dos fichas consecutivas con al menos un extremo libre.
        Patrones:
        0 P P
        P P 0
        """
        boards = boards.to(self.device)
        batch_size = boards.size(0)
        res = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

        directions = [
            (0, 1),    # horizontal
            (1, 0),    # vertical
            (1, 1),    # diagonal principal
            (1, -1),   # diagonal secundaria
        ]

        for dr, dc in directions:
            for r in range(5):
                for c in range(5):
                    r0 = r
                    c0 = c
                    r1 = r + dr
                    c1 = c + dc

                    if not (0 <= r1 < 5 and 0 <= c1 < 5):
                        continue

                    pair = (
                        (boards[:, r0, c0] == player) &
                        (boards[:, r1, c1] == player)
                    )

                    before_free = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
                    after_free = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

                    r_before = r - dr
                    c_before = c - dc
                    if 0 <= r_before < 5 and 0 <= c_before < 5:
                        before_free = boards[:, r_before, c_before] == 0

                    r_after = r + 2 * dr
                    c_after = c + 2 * dc
                    if 0 <= r_after < 5 and 0 <= c_after < 5:
                        after_free = boards[:, r_after, c_after] == 0

                    res |= pair & (before_free | after_free)

        return res.float()
        
    
    

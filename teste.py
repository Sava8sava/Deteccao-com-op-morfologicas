import os 
import cv2
import numpy as np 

'''
    Mapa de transformações morfologicas:
    E = erosão 
    D = Dilatação 
    O = abertura 
    C = fechamento
    ROAD = Extração de Ruas (Black Top-Hat)
'''

class Pipeline: 
    def __init__(self,path_to_images : str,processed_ipath : str, morp_map : str ,kernel):
        
        #caminho para a images
        self.base_path = path_to_images
        self.images_path_list = self.get_image_list(path_to_images)
        if not self.images_path_list:
            return 
        
        #matriz das images originais 
        self.image_list = [] 
        self.image_list = self.open_images(self.images_path_list)
        if not self.image_list:
            return 
            
        
        #pre-processamento
        self.pro_path = processed_ipath 
        self.processed_images = []
        self.processed_images = self.pre_process(self.image_list,self.images_path_list)
        if not self.processed_images:
            return 
        
        # Segmentação e Operações Morfológicas
        self.binary_images = []
        self.morph_images = []


        # Extração dedicada para ruas (usa as imagens em escala de cinza processadas)
        self.binary_images = self.extract_roads_for_classification(self.processed_images)
        if not self.binary_images:
            return
        
        if morp_map != "":
            self.morph_images = self.morphology_pipeline(self.binary_images,morp_map,kernel)
            if not self.morph_images:
                return
        else:
            self.morph_images = self.binary_images
        
    
    def get_image_list(self,path_to_images : str):
        try: 
            return os.listdir(path_to_images)
        except FileNotFoundError:
            print("arquivos não encontrados")
            return 
    
    def open_images(self,images_names):
        loaded_images = []
        try:
            for image_name in images_names:
                fullpath = os.path.join(self.base_path,image_name)
                image = cv2.imread(fullpath,cv2.IMREAD_GRAYSCALE)#já salva em escala de cinza 
                if image is not None:
                    loaded_images.append(image)
                else:
                    print(f"Arquivo {fullpath} não encontrado ou corrompido")
            return loaded_images
        except FileNotFoundError:
            print("arquivo(s) não encontrados")
            return 
    
    def visualization(self,image_list):
        MAX_WIDTH = 800
        for i,image in enumerate(image_list):
            height,width = image.shape[:2]
            if width>MAX_WIDTH:
                scale_factor = MAX_WIDTH/width
                new_heigth = int(height * scale_factor)
                new_image = cv2.resize(image,(MAX_WIDTH,new_heigth),interpolation=cv2.INTER_LINEAR)
            else:
                new_image = image 

            cv2.imshow(f"Imagem{i}",new_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


    def get_histograms(self):
        pass 
    
    def pre_process(self,image_list,images_path_list):
        pro_images = []
        CONTRAST_LIMIT = 5.0
        #CLAHE (Contrast Limited Adaptive Histogram Equalization).
        #calcula o contraste local durante a equalização 
        clahe = cv2.createCLAHE(clipLimit=CONTRAST_LIMIT,tileGridSize=(8,8))
        try:
            for i,image in enumerate(image_list):
                #fullpath = os.path.join(self.pro_path,self.images_path_list[i])
                #processed_image = cv2.GaussianBlur(image,(11,11),1)
                processed_image = clahe.apply(image)
                if processed_image is not None:
                    pro_images.append(processed_image)
                else:
                    print(f"Não foi possivel pre-processar a imagem - {images_path_list[i]}")
            
            return pro_images

        except Exception as e:
            print(f"Erro durante o pre-processamento:{e}")
    
    def limiarization(self,images):
        binary_images = [] 
        try:
            for image in images:
                _,bin_image = cv2.threshold(image,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
                if bin_image is not None:
                    binary_images.append(bin_image)
                else:
                    print("Erro em bin_image")
                
            return binary_images
        except Exception as e:
            print(f"Erro ao limiarizar as imagens - {e}")
            return
    
    def morphology_pipeline(self,imagens,morp_map : str,kernel):
        morph_images = []
        try:
            for image in imagens:
                for op in morp_map:
                    if op.upper() == "E":
                        image = cv2.erode(image,kernel,iterations=1)
                    elif op.upper() == "D":
                        image = cv2.dilate(image,kernel,iterations=1)
                    elif op.upper() == "O":
                        image = cv2.morphologyEx(image, cv2.MORPH_OPEN,kernel)
                    elif op.upper() == "C":
                        image = cv2.morphologyEx(image, cv2.MORPH_CLOSE,kernel)
                    else:
                        print("erro no mapa,nehuma operação passada")
                if image is not None:
                    morph_images.append(image)
                else:
                    print("imagem None")
            return morph_images

        except Exception as e:
            print("erro ao aplicar transformações morfologicas")
            
    # NOVO MÉTODO PARA EXTRAÇÃO DE RUAS
    def extract_roads_for_classification(self, images):
        """
        Aplica Black Top-Hat e binarização para realçar estradas (características escuras e lineares)
        em imagens em escala de cinza.
        """
        road_highlighted_images = []
        
        # Kernel grande e genérico para Top-Hat (tamanho deve ser maior que a largura da estrada)
        kernel_size = 25 
        kernel_general = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        try:
            for image in images:
                # 1. Black Top-Hat: Realça feições escuras em um fundo mais claro (e.g., asfalto escuro).
                black_top_hat = cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel_general)
                
                # 2. Binarização: Segmenta as feições realçadas (ruas).
                # Usamos THRESH_BINARY normal, pois o Black Top-Hat deixa as feições em destaque mais brilhantes.
                _, segmented_road = cv2.threshold(black_top_hat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                
                # 3. Limpeza morfológica opcional (Abertura para remover pequenos ruídos)
                cleaning_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                final_image = cv2.morphologyEx(segmented_road, cv2.MORPH_OPEN, cleaning_kernel, iterations=1)

                road_highlighted_images.append(final_image)
            
            return road_highlighted_images
            
        except Exception as e:
            print(f"Erro ao extrair ruas com morfologia: {e}")
            return

if __name__ == "__main__":
    path = "Imagens/imagens_originais"
    pre_processed_path = "Imagens/processadas"
    
    # O kernel não será usado no modo "ROAD", mas é necessário para a função, então mantemos um default.
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    
    # Altere o mapa para "ROAD" para ativar a extração de ruas
    map = "D" 
    
    data = Pipeline(path,pre_processed_path,map,kernel)
    if data.morph_images:
            data.visualization(data.morph_images)

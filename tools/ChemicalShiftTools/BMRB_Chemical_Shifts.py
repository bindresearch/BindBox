import numpy as np
import polars as pl
from pathlib import Path
from typing import List, Union
from numpy.typing import NDArray
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import leastsq
from itertools import combinations
import darkdetect




# This page creates a dashboard of bmrb chemical shift information



st.set_page_config(layout="wide")


colors = px.colors.qualitative.Alphabet

residues = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP','TYR','VAL']

color_dictionary = {}
for i, r in enumerate(residues):
    color_dictionary[r] = colors[i]

# Adding a colour for no residue (required when plotting all preceding/following residues)
color_dictionary['No residue'] = colors[len(residues)]


class bmrb_dashboard():
    """
    This class will produce the dashboard to show the data
    """
    def __init__(self):
        self.residues = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP','TYR','VAL']
        # Load the data
        data_disordered = self.read_data('./Shifts_Disordered/')
        self.data_disordered = data_disordered.with_columns(pl.lit('Disordered residues').alias('Dataset'))



        # Temperature and pH corrected data to pH 7.0 and a temperature of 298K (terminal residues omitted)
        data_disordered_corrected = self.read_data('./Shifts_Disordered_Corrected/')
        data_disordered_corrected = self.cast_datatypes(data_disordered_corrected)
        self.data_disordered_corrected = data_disordered_corrected.with_columns(pl.lit('Disordered residues (corrected)').alias('Dataset'))
        self.data_disordered_corrected = self.data_disordered_corrected.with_columns((pl.col('chemical shifts (ppm)')+pl.col('correction addition')).alias('chemical shifts (ppm)'))
        self.data_disordered_corrected = self.data_disordered_corrected.drop('correction addition')
        self.data_disordered_corrected = self.data_disordered_corrected.drop('potenci predicted')


        # Temperature and pH corrected data to pH 7.0 and a temperature of 298K (terminal residues omitted)
        data_disordered_corrected_referenced = self.read_data('./Shifts_Disordered_Corrected_Referenced/')
        data_disordered_corrected_referenced = self.cast_datatypes(data_disordered_corrected_referenced)
        self.data_disordered_corrected_referenced = data_disordered_corrected_referenced.with_columns(pl.lit('Disordered residues (corrected+referenced)').alias('Dataset'))
        self.data_disordered_corrected_referenced = self.data_disordered_corrected_referenced.with_columns((pl.col('chemical shifts (ppm)')-pl.col('referencing offset (ppm)')).alias('chemical shifts (ppm)'))
        self.data_disordered_corrected_referenced = self.data_disordered_corrected_referenced.drop('correction addition')
        self.data_disordered_corrected_referenced = self.data_disordered_corrected_referenced.drop('potenci predicted')
        self.data_disordered_corrected_referenced = self.data_disordered_corrected_referenced.drop('referencing offset (ppm)')
        self.data_disordered_corrected_referenced = self.data_disordered_corrected_referenced.drop('mean BMRB shifts (ppm)')
        self.data_disordered_corrected_referenced = self.data_disordered_corrected_referenced.drop('standard deviation BMRB shifts (ppm)')


        data_all = self.read_data('./Shifts_All/')
        self.data_all = data_all.with_columns(pl.lit('All residues').alias('Dataset'))


        data_structured = self.read_data('./Shifts_Structured/')
        self.data_structured = data_structured.with_columns(pl.lit('Structured residues').alias('Dataset'))
        self.potenci_shifts = self.define_POTENCI_shifts()


        self.atom_names = self.get_atom_names(data_all)
        self.sample_state_options = self.get_sample_states(data_all)

        self.organism_superkingdoms = self.get_superkingdoms(data_all)
        self.organism_common_names = self.get_common_names(data_all)

        dashboard = self.create_dashboard()
        if(dashboard==True):
            dataframe, fig = self.plot_data()        
            
            # Adding the figure plot
            if(fig != None):
                fig_aa = self.plot_amino_acid(dataframe)
                col1, col2 = st.columns([3,1], vertical_alignment="center")
                col1.plotly_chart(fig, width='stretch', config={"toImageButtonOptions": {"format": "svg","height": 600,"width": 800,"scale": 1}})        
                col2.plotly_chart(fig_aa, config = {'displayModeBar': False}, width='stretch')
                self.add_download_button(dataframe)

            # Add referencing information to the BMRB
            st.text("Chemical shift source: Biomolecular Magnetic Resonance Data Bank (BMRB) - September 2025")
            st.markdown("https://doi.org/10.1093/nar/gkac1050")
            st.markdown("https://bmrb.io")
            st.text("* Note that mis-assigned residues are not omitted from the results.")

            st.link_button("Provide Feedback", url="https://docs.google.com/forms/d/e/1FAIpQLSdvcsrynionageGwpyUYVL6TBPj2Dktx0R4hJQDHUTr6b574g/viewform?usp=header")



    
    @st.cache_resource
    def read_data(_self, file_path: str):
        """
        Read the dataframes and then return
        """

        for i, residue in enumerate(residues):
            file = Path(file_path+residue+'.parquet')
            df = pl.scan_parquet(file)
            if(i==0):
                df_total = df
            else:
                df_total = pl.concat([df_total, df], how='vertical')

        return df_total

    
    
    @st.cache_data
    def get_atom_names(_self, _data_all):
        return sorted(_data_all.select('atom').unique().collect().to_series().to_list())
    
    @st.cache_data
    def get_sample_states(_self, _data_all):
        states = _data_all.select('sample state').unique().collect().to_series().to_list()
        # Move solution and solid to the start of the list
        states.remove('solution')
        states.remove('solid')
        states = ['solution', 'solid'] + states
        return states
    
    @st.cache_data
    def get_superkingdoms(_self, _data_all):
        superkingdoms = _data_all.select('organism superkingdom').unique().collect().to_series().to_list()
        # Move All, Eukaryota, Prokaryota to the start of the list
        superkingdoms.remove('eukaryote')
        superkingdoms.remove('prokaryote')
        superkingdoms = ['All', 'eukaryote', 'prokaryote'] + superkingdoms
        return superkingdoms
    
    @st.cache_data
    def get_common_names(_self, _data_all):
        common_names = _data_all.select('organism common name').unique().collect().to_series().to_list()
        # Move All, Eukaryota, Prokaryota to the start of the list
        common_names.remove('human')
        common_names = ['All', 'human', 'non-human'] + common_names
        return common_names
        

        
    def add_download_button(self, dataframe):
        """
        Create a download button if the dataframe contains data.
        """
        if(type(dataframe)!=None):
            st.download_button(
                label="Download Plot Data",
                data=self.convert_for_download(dataframe),
                file_name="dashboard_data.csv",
                mime="text/csv",
                icon=":material/download:",
            )


    def cast_datatypes(self, dataframe):
        """
        Cast the datatypes of each column in the dataframe to achieve consistency
        between different data frames (e.g. disordered and disordered corrected dataframes)
        """
        dataframe = dataframe.cast({'temperature (K)': pl.String})
        dataframe = dataframe.cast({'pH': pl.String})
        dataframe = dataframe.cast({'pressure (atm)': pl.String})
        dataframe = dataframe.cast({'ionic strength (M)': pl.String})

        return dataframe



    def define_POTENCI_shifts(self):
        """
        Returns a dictionary of POTENCI central shifts obtained from
        https://github.com/protein-nmr/POTENCI/blob/master/potenci1_3.py
        on 06/10/2025.
        """
        tablecent='''aa C CA CB N H HA HB
ALA 177.44069  52.53002  19.21113 125.40155   8.20964   4.25629   1.31544
CYS 174.33917  58.48976  28.06269 120.71212   8.29429   4.44261   2.85425
ASP 176.02114  54.23920  41.18408 121.75726   8.28460   4.54836   2.60054
GLU 176.19215  56.50755  30.30204 122.31578   8.35949   4.22124   1.92383
PHE 175.42280  57.64849  39.55984 121.30500   8.10906   4.57507   3.00036
GLY 173.83294  45.23929  None     110.09074   8.32746   3.91016   None
HIS 175.00142  56.20256  30.60335 120.69141   8.27133   4.55872   3.03080
ILE 175.88231  61.04925  38.68742 122.37586   8.06407   4.10574   1.78617
LYS 176.22644  56.29413  33.02478 122.71282   8.24902   4.25873   1.71982
LEU 177.06101  55.17464  42.29215 123.48611   8.14330   4.28545   1.54067
MET 175.90708  55.50643  32.83806 121.54592   8.24848   4.41483   1.97585
ASN 174.94152  53.22822  38.87465 119.92746   8.37189   4.64308   2.72756
PRO 176.67709  63.05232  32.03750 137.40612   None      4.36183   2.03318
GLN 175.63494  55.79861  29.44174 121.49225   8.30042   4.28006   1.97653
ARG 175.92194  56.06785  30.81298 122.40365   8.26453   4.28372   1.73437
SER 174.31005  58.36048  63.82367 117.11419   8.25730   4.40101   3.80956
THR 174.27772  61.86928  69.80612 115.48126   8.11378   4.28923   4.15465
VAL 175.80621  62.20156  32.77934 121.71912   8.06572   4.05841   1.99302
TRP 175.92744  57.23836  29.56502 122.10991   7.97816   4.61061   3.18540
TYR 175.49651  57.82427  38.76184 121.43652   8.05749   4.51123   2.91782'''

        potenci_dict = {}
        for i, line in enumerate(tablecent.split('\n')):
            if(i==0):
                continue
            line = line.split()
            potenci_dict[line[0]] = {}
            potenci_dict[line[0]]['C'] = float(line[1])
            potenci_dict[line[0]]['CA'] = float(line[2])
            try:
                potenci_dict[line[0]]['CB'] = float(line[3])
            except:
                potenci_dict[line[0]]['CB'] = None
            potenci_dict[line[0]]['N'] = float(line[4])
            try:
                potenci_dict[line[0]]['H'] = float(line[5])
            except:
                potenci_dict[line[0]]['H'] = None
            try:
                potenci_dict[line[0]]['HA'] = float(line[6])
            except:
                potenci_dict[line[0]]['HA'] = None
            try:
                potenci_dict[line[0]]['HB'] = float(line[7])
            except:
                potenci_dict[line[0]]['HB'] = None
            
        return potenci_dict


    

    def create_dashboard(self):
        """
        Create all the options that the user can interact with on the
        dashboard.
        """
        st.title("Chemical Shift Data Dashboard")
        # Add logo to the sidebar
        st.logo('./bind-logo-alpha.svg', size="large", link="https://bindresearch.org", icon_image='./bind-logo-alpha.svg')
        # Creating a subsection to select data to plot
        st.sidebar.subheader("Data selection:")
        # options = ['Individual amino acid/atom', 'Individual amino acid/atom 2D', 'Individual amino acid/atom 3D', 'All amino acids for selected atom', 'All amino acids for selected atom 2D', 'All amino acids for selected atom 3D','All atoms for selected amino acid']
        options = ['Individual amino acid/atom', 'Individual amino acid/atom 2D',  'All amino acids for selected atom', 'All amino acids for selected atom 2D', 'All atoms for selected amino acid']
        self.overlays = st.sidebar.selectbox(label = '', options=options)
        
        if(self.overlays == 'Individual amino acid/atom'):
            self.residue = st.sidebar.selectbox("Select Amino Acid:", self.residues)
            atom_list_jumbled = self.data_disordered.filter(pl.col('residue')==self.residue).select('atom').unique().collect().to_series().to_list()
            atom_list = []
            for name in self.atom_names:
                if(name in atom_list_jumbled):
                    atom_list.append(name)
            self.atom = st.sidebar.selectbox("Select Atom:", atom_list)
        elif(self.overlays == "All atoms for selected amino acid"):
            self.residue = st.sidebar.selectbox("Select Amino Acid:", self.residues)
        elif(self.overlays == 'All amino acids for selected atom'):
            self.atom = st.sidebar.selectbox("Select Atom:", self.atom_names)
        elif(self.overlays == 'Individual amino acid/atom 2D'):
            self.atom_2D = st.sidebar.selectbox("Select Atom 2D:", ['H-N', 'HA-CA', 'C-N (1-bond)', 'C-N (2-bond)', 'CA-N', 'HB-CB', 'CA-CB', 'H-HA','HA-N', 'HG-CG', 'HD-CD','HA-C', 'H-C', 'H-C (HA-CA + HB-CB + HG-CG + HD-CD)'])
            if(self.atom_2D=='C-N'):
                self.residue = st.sidebar.selectbox("Select Amino Acid (for N atom):", self.residues, help='All residues for the i-1 C carbonyl atom are shown unless filtered manually.')
            else:
                self.residue = st.sidebar.selectbox("Select Amino Acid:", self.residues)
        elif(self.overlays == 'Individual amino acid/atom 3D'):
            self.residue = st.sidebar.selectbox("Select Amino Acid:", self.residues)
            self.atom_3D = st.sidebar.selectbox("Select Atom 3D:", ['HA-CA-N', 'HA-CA-C', 'H-N-CA'])
        elif(self.overlays == 'All amino acids for selected atom 3D'):
            self.residue = st.sidebar.selectbox("Select Amino Acid:", self.residues)
            self.atom_3D = st.sidebar.selectbox("Select Atom 3D:", ['HA-CA-N', 'HA-CA-C', 'H-N-CA'])
        else:
            self.atom_2D = st.sidebar.selectbox("Select Atom 2D:", ['H-N', 'HA-CA', 'C-N', 'CA-N', 'HB-CB', 'CA-CB', 'HA-N', 'H-HA', 'HG-CG', 'HD-CD', 'HA-C', 'H-C', 'H-C (HA-CA + HB-CB + HG-CG + HD-CD)'], help='Each residue type is defined by the residue of the nitrogen (N) atom. For each residue type, all possible carbonyl carbon (C) i-1 residues are included unless manually filtered.')

        # Creating a subsection to select which residues to plot (disordered or all residues)
        st.sidebar.subheader("Residues to plot:")
        help_disordered = """Disordered residues are those which are in regions of a protein with an\nAlphaFold2 pLDDT score < 70 for 30+ continuous residues."""
        self.show_disordered = st.sidebar.checkbox("Disordered residues", value=True, help=help_disordered)
        help_disordered_corrected = """These chemical shifts are from solution state measurements and have been pH and temperature adjusted to pH=7.0, temperature=298K using pH and temperature corrections in POTENCI (Frans Mulder lab - https://doi.org/10.1007/s10858-018-0166-5). Note that this dataset contains only chemical shifts obtained in the following conditions: pH=1-14, temperature=273-330K, ionic strength=0-1M, pressure= 1 atm. N and C terminal residues are also omitted."""
        self.show_disordered_corrected = st.sidebar.checkbox("Disordered residues (pH/temperature corrected)", value=False, help=help_disordered_corrected)
        help_disordered_corrected_referenced = """These chemical shifts are from solution state measurements and have been pH and temperature adjusted to pH=7.0, temperature=298K followed by the application of a referencing correction. The reference correction was determined using the referencing method in the SpinForecast manuscript (https://tools.bindresearch.org/bindbox/SpinForecast). Temperature and pH corrections are applied using the method in POTENCI (Frans Mulder lab - https://doi.org/10.1007/s10858-018-0166-5). Note that this dataset contains only chemical shifts obtained in the following conditions: pH=1-14, temperature=273-330K, ionic strength=0-1M, pressure= 1 atm. N and C terminal residues are also omitted. """
        self.show_disordered_corrected_referenced = st.sidebar.checkbox("Disordered residues (pH/temperature corrected + referenced)", value=False, help=help_disordered_corrected_referenced)
        self.show_all = st.sidebar.checkbox("All residues")
        help_structured = """Structured residues are residues not classed as disordered by our definition and excludes residues from proteins described as disordered by the author in the BMRB entry (under physical state). Residues proteins classified as having a denatured physical state are also omitted."""
        self.show_structured = st.sidebar.checkbox("Structured residues", help=help_structured)
        
        # Creating a subsection to filter by following/preceding residue
        count=0
        if(self.overlays == 'Individual amino acid/atom' or self.overlays == 'Individual amino acid/atom 2D'):
            st.sidebar.subheader("Preceding/following residue:")
            self.filter_by_preceding = st.sidebar.checkbox("Filter by preceding residue")
            if(self.filter_by_preceding):
                self.preceding_residue = st.sidebar.selectbox("Preceding residue:", self.residues)
                if(self.overlays == 'Individual amino acid/atom' or self.overlays == 'Individual amino acid/atom 2D'):
                    show_array = [self.show_disordered, self.show_disordered_corrected, self.show_disordered_corrected_referenced, self.show_all, self.show_structured]
                    if(show_array.count(True)==1):
                        self.overlay_preceding = st.sidebar.checkbox("Overlay all preceding residues")
                        count += 1
            
            
            self.filter_by_following = st.sidebar.checkbox("Filter by following residue")
            if(self.overlays == 'Individual amino acid/atom 2D' and self.atom_2D == 'C-N (1-bond)'):
                self.filter_by_following = False
            if(self.filter_by_following):
                self.following_residue = st.sidebar.selectbox("Following residue:", self.residues)
                if(self.overlays == 'Individual amino acid/atom' or self.overlays == 'Individual amino acid/atom 2D'):
                    show_array = [self.show_disordered, self.show_disordered_corrected, self.show_disordered_corrected_referenced, self.show_all, self.show_structured]
                    if(show_array.count(True)==1):
                        self.overlay_following = st.sidebar.checkbox("Overlay all following residues")
                        count+=1


        # Creating a subsection to select which conditions to screen through
        st.sidebar.subheader("Experimental conditions:")
        self.filter_by_sample_state = st.sidebar.checkbox("Filter by sample state", help="e.g. solution, solid, gel etc.")
        if(self.filter_by_sample_state):
            self.sample_state = st.sidebar.selectbox(label='Sample state:', options=self.sample_state_options)
        
        self.filter_by_temperature = st.sidebar.checkbox("Filter by temperature")
        if(self.filter_by_temperature):
            st.sidebar.markdown("Temperature range (K):")
            col1, col2 = st.sidebar.columns(2)
            with col1:
                self.tmin = st.text_input("Min", value = 273, key='temp min')
            with col2:
                self.tmax = st.text_input("Max", value = 373, key='temp max')
        self.filter_by_pH = st.sidebar.checkbox("Filter by pH")
        if(self.filter_by_pH):
            st.sidebar.markdown("pH range:")
            col1_pH, col2_pH = st.sidebar.columns(2)
            with col1_pH:
                self.pH_min = st.text_input("Min", value = 0, key='pH min')
            with col2_pH:
                self.pH_max = st.text_input("Max", value = 14, key='pH max')
        self.filter_by_pressure = st.sidebar.checkbox("Filter by pressure")
        if(self.filter_by_pressure):
            st.sidebar.markdown("Pressure range (atm):")
            col1_atm, col2_atm = st.sidebar.columns(2)
            with col1_atm:
                self.pressure_min = st.text_input("Min", value = 0, key='pressure min')
            with col2_atm:
                self.pressure_max = st.text_input("Max", value = 10, key='pressure max')
        self.filter_by_ion_strength = st.sidebar.checkbox("Filter by ion strength")
        if(self.filter_by_ion_strength):
            st.sidebar.markdown("Ionic strength range (M):")
            col1_M, col2_M = st.sidebar.columns(2)
            with col1_M:
                self.ion_stength_min = st.text_input("Min", value = 0, key='ionic strength min')
            with col2_M:
                self.ion_stength_max = st.text_input("Max", value = 5, key='ionic strength max')
        # Creating a section to filter by features of the organism such as organism superkingdom and common name
        st.sidebar.subheader("Organism information:")
        self.superkingdom = st.sidebar.selectbox("Superkingdom:", self.organism_superkingdoms)
        self.common_name = st.sidebar.selectbox("Common name:", self.organism_common_names)
        # Creating a subsection to update options for plotting such as histogram bin widths
        st.sidebar.subheader("Plot options:")
        if(self.overlays == 'Individual amino acid/atom 3D' or self.overlays == 'All amino acids for selected atom 3D'):
            self.bin_width = st.sidebar.text_input('Histogram x bin width (ppm)', value="0.1")
            self.bin_width2 = st.sidebar.text_input('Histogram y bin width (ppm)', value="1.0")
            self.bin_width3 = st.sidebar.text_input('Histogram z bin width (ppm)', value="1.0")
        elif(self.overlays == 'Individual amino acid/atom 2D' or self.overlays=='All amino acids for selected atom 2D'):
            if(self.atom_2D == 'H-N' or self.atom_2D == 'HA-CA' or self.atom_2D=='HB-CB' or self.atom_2D=='HG-CG' or self.atom_2D=='HD-CD' or self.atom_2D == 'H-C (HA-CA + HB-CB + HG-CG + HD-CD)'):
                self.bin_width = st.sidebar.text_input('Histogram x bin width (ppm)', value="0.1")
                self.bin_width2 = st.sidebar.text_input('Histogram y bin width (ppm)', value="1")
            elif(self.atom_2D == 'H-HA' or self.atom_2D == 'HA-HB'):
                self.bin_width = st.sidebar.text_input('Histogram x bin width (ppm)', value="0.1")
                self.bin_width2 = st.sidebar.text_input('Histogram y bin width (ppm)', value="0.1")
            else:
                self.bin_width = st.sidebar.text_input('Histogram x bin width (ppm)', value="1")
                self.bin_width2 = st.sidebar.text_input('Histogram y bin width (ppm)', value="1")
            
        else:
            self.bin_width = st.sidebar.text_input('Histogram bin width (ppm)', value="0.1")

        self.remove_outliers = st.sidebar.checkbox("Remove outliers")
        if(self.remove_outliers):
            self.sigma_box = st.sidebar.text_input('Exclude values +/- nσ, n:', value="3", help='In the case where there are multiple histograms overlaid, this exclusion will be applied to each histogram independently.')
        
        if(self.overlays == 'Individual amino acid/atom'):
            popup_text = """Available when Individual amino acid/atom is checked and one of Disordered residues/All residues/Structured residues is checked"""
            self.overlay_fit = st.sidebar.checkbox("Overlay fitted gaussian", help=popup_text)
            popup_text = """Available when Individual amino acid/atom is checked"""
            self.overlay_potenci = st.sidebar.checkbox("Overlay POTENCI random coil values", help=popup_text)

        if(count==2):
            if(self.overlay_preceding and self.overlay_following):
                st.error(body = 'Either overlay all preceding residue or overlay all following residues can be selected, not both. Please deselect one option.',icon="🚨")
                return False
        return True



    
    def plot_amino_acid(self, dataframe):
        """
        Plot a general schematic for amino acid atoms and show in colour
        the current atoms being looked at.
        """

        fig_aa = make_subplots(rows=1, cols=1, specs=[[{'secondary_y': False}]])
        atoms = dataframe.select('atom').unique().collect().to_series().to_list()
        coordinate_dictionary = {'H':(-1,-1), 'N': (-1,0), 'HA': (0,-1), 'CA': (0,0), 'C': (1,0), 'CB': (0,1), 'HB': [(1,1), (-1,1)], 'CG': (0,2), 'HG': [(-1,2), (1,2)], 'CD/ND': (0,3), 'HD': [(1,3), (-1,3)], 'CE/NE': (0,4), 'HE': [(1,4), (-1,4)], 'CZ/NZ': (0,5), 'HZ': [(1,5), (-1,5)], 'CH/NH': (0,6), 'HH': [(1,6), (-1,6)]}
        
        coords = []
        for coord in coordinate_dictionary.values():
            if(type(coord[0])==int):
                coords.append(coord)
            else:
                for c in coord:
                    coords.append(c)

        def distance(p1, p2):
            """calculating the distance between the two points"""
            return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

        def find_unit_distance_pairs(points, tolerance=1e-9):
            """
            returning all pairs of atoms separated by a distance of 1
            """
            pairs = []
            for p1, p2 in combinations(points, 2):
                if p1[0] == p2[0] and p1[0] != 0:
                    if(p1[0]!=-1 or p1[1]!=-1):
                        continue
                if(p1[1] == -1 and p2[1] == -1):
                    continue
                if abs(distance(p1, p2) - 1) <= tolerance:
                    pairs.append((p1, p2))
            return pairs

        # Plot bonds between atoms which are separated by a length of 1
        bonds_to_plot = find_unit_distance_pairs(coords)
                
        for bond in bonds_to_plot:
            coords1 = bond[0]
            coords2 = bond[1]
            if(type(coords1)==list):
                for coord1 in coords1:
                    fig_aa.add_trace(go.Scatter(x=[coord1[0], coords2[0]], y=[coord1[1], coords2[1]], mode='lines',line_color='gray', text='', showlegend=False, hoverinfo="skip"), row=1, col=1)
            elif(type(coords2)==list):
                for coord2 in coords2:
                    fig_aa.add_trace(go.Scatter(x=[coords1[0], coord2[0]], y=[coords1[1], coord2[1]], mode='lines', line_color='gray', text='', showlegend=False, hoverinfo="skip"), row=1, col=1)
            else:
                fig_aa.add_trace(go.Scatter(x=[coords1[0], coords2[0]], y=[coords1[1], coords2[1]], mode='lines', line_color='gray', text='', showlegend=False, hoverinfo="skip"), row=1, col=1)
            
            
        # Add in wildcard bonds
        fig_aa.add_trace(go.Scatter(x=[-2,-1], y=[0, 0], mode='lines', line_color='gray', text='', showlegend=False, hoverinfo="skip"), row=1, col=1)
        fig_aa.add_trace(go.Scatter(x=[1,2], y=[0, 0], mode='lines', line_color='gray', text='', showlegend=False, hoverinfo="skip"), row=1, col=1)


        # If self.atom_2D is C-N (1-bond) then the C(i-1)-CA(i-1) bond needs to be plotted as the wildcard
        try:
            if(self.atom_2D == 'C-N (1-bond)'):
                fig_aa.add_trace(go.Scatter(x=[-3,-2], y=[0, 0], mode='lines', line_color='gray', text='', showlegend=False, hoverinfo="skip"), row=1, col=1)
        except:
            pass

        for atom, coords in coordinate_dictionary.items():
            if(atom in atoms):
                try:
                    if(atom=='C' and self.atom_2D == 'C-N (1-bond)'):
                        color = 'lightgray'
                    else:
                        color = "#F5979A"
                except:
                    color = "#F5979A"
            else:
                color = 'lightgray'
            if(type(coords[0])!=int):
                for coord in coords:
                    fig_aa.add_trace(go.Scatter(
                    x=[coord[0]], y=[coord[1]],
                    mode='markers',
                    marker = dict(size=25,color=color),
                    showlegend=False,
                    text='',
                    hoverinfo="skip"
                        ))
            else:
                fig_aa.add_trace(go.Scatter(
                    x=[coords[0]], y=[coords[1]],
                    mode='markers',
                    marker = dict(size=25,color=color),
                    showlegend=False,
                    text='',
                    hoverinfo="skip"
                ))

            try:
                if(self.atom_2D == 'C-N (1-bond)'):
                    color = "#F5979A"
                    fig_aa.add_trace(go.Scatter(
                    x=[-2], y=[0],
                    mode='markers',
                    marker = dict(size=25,color=color),
                    showlegend=False,
                    text='',
                    hoverinfo="skip"
                    ))
            except:
                pass

        

        # Add the atom names to each coordinate
        x = []
        y = []
        text = []

        for atom, coords in coordinate_dictionary.items():
            if(type(coords[0])!=int):
                for coord in coords:
                    x.append(coord[0])
                    y.append(coord[1])
                    text.append(atom)
            else:
                x.append(coords[0])
                y.append(coords[1])
                text.append(atom)
            
            try:
                if(self.atom_2D == 'C-N (1-bond)'):
                    x.append(-2)
                    y.append(0)
                    text.append('C')
            except:
                pass

        
        fig_aa.add_trace(go.Scatter(
            x=x,
            y=y,
            text=text,
            mode='text',
            showlegend=False,
            zorder=1,
            hoverinfo="skip"
        ), row=1, col=1)


        fig_aa.update_xaxes(showgrid=False, zeroline=False, showticklabels=False)
        fig_aa.update_yaxes(showgrid=False, zeroline=False, showticklabels=False)

        fig_aa.update_layout(title={ 'text' : 'General Amino Acid<br>Atom Naming<br>Convention', 'x':0.5, 'xanchor': 'center' })

        return fig_aa
    
    
    def get_filtered_data(self, structure: str, atom: str = '', residue: str = ''):
        """
        Filter the data in the dataframe by the current user selected options.
        
        Parameters
        ----------
        structure : str
                    Whether to select for disordered residues (disordered), all residues (all) or
                    structured residues (structured)
        atom : str
               Filter by atom type (e.g. H or CA)
        residue : str
                  Filter by residue type (e.g. ARG or LYS)

        Returns
        -------
        dataframe : pd.DataFrame
                    Dataframe of filtered data to plot
        """

        if(structure == 'disordered'):
            dataframe = self.data_disordered
        elif(structure == 'disordered (corrected)'):
            dataframe = self.data_disordered_corrected
        elif(structure == 'disordered (corrected+referenced)'):
            dataframe = self.data_disordered_corrected_referenced
        elif(structure == 'all'):
            dataframe = self.data_all
        else:
            dataframe = self.data_structured
        
        if(atom!=''):
            dataframe = dataframe.filter(pl.col('atom')==atom)

        if(residue!=''):
            dataframe = dataframe.filter(pl.col('residue')==residue)

        dataframe = self.filter_data_by_condition(dataframe)
        dataframe = self.filter_by_organism(dataframe)
        if(self.overlays == 'Individual amino acid/atom' or self.overlays == 'Individual amino acid/atom 2D'):
            if(self.filter_by_preceding):
                    try:
                        if(self.overlay_preceding!=True):
                            try:
                                if(self.atom_2D != 'C-N (1-bond)'):
                                    dataframe = self.filter_data_by_neighboring_residues(dataframe, preceding_residue=self.preceding_residue)
                            except:
                                dataframe = self.filter_data_by_neighboring_residues(dataframe, preceding_residue=self.preceding_residue)
                    except:
                        try:
                            if(self.atom_2D != 'C-N (1-bond)'):
                                dataframe = self.filter_data_by_neighboring_residues(dataframe, preceding_residue=self.preceding_residue)
                        except:
                            dataframe = self.filter_data_by_neighboring_residues(dataframe, preceding_residue=self.preceding_residue)
            if(self.filter_by_following):
                if(self.overlays == 'Individual amino acid/atom' or self.overlays == 'Individual amino acid/atom 2D'):
                    try:
                        if(self.overlay_following!=True):
                            dataframe = self.filter_data_by_neighboring_residues(dataframe, following_residue=self.following_residue)
                    except:
                        dataframe = self.filter_data_by_neighboring_residues(dataframe, following_residue=self.following_residue)
        return dataframe
    
    def filter_data_by_neighboring_residues(self, dataframe, preceding_residue: str = '', following_residue: str = ''):
        """
        Filter the dataframe by preceding residue and following residue.

        e.g. show all ALA residues that are followed by PRO etc.
        """
        
        if(preceding_residue != ''):
            dataframe = dataframe.filter(pl.col('preceding residue type')==preceding_residue)
        if(following_residue != ''):
            dataframe = dataframe.filter(pl.col('following residue type')==following_residue)

        return dataframe
        

    def filter_data_by_condition(self, dataframe):
        """
        Filter the data by condition such as temperature, pH, ionic strength
        and pressure and return the updated dataframe.
        """
        if(self.filter_by_sample_state == True):
            dataframe = dataframe.filter(pl.col('sample state')==self.sample_state)
        if(self.filter_by_temperature):
            dataframe = dataframe.filter(pl.col('temperature (K)').cast(pl.Float64, strict=False)>=float(self.tmin))
            dataframe = dataframe.filter(pl.col('temperature (K)').cast(pl.Float64, strict=False)<=float(self.tmax))
        if(self.filter_by_pH):
            dataframe = dataframe.filter(pl.col('pH').cast(pl.Float64, strict=False)>=float(self.pH_min))
            dataframe = dataframe.filter(pl.col('pH').cast(pl.Float64, strict=False)<=float(self.pH_max))
        if(self.filter_by_pressure):
            dataframe = dataframe.filter(pl.col('pressure (atm)').cast(pl.Float64, strict=False)>=float(self.pressure_min))
            dataframe = dataframe.filter(pl.col('pressure (atm)').cast(pl.Float64, strict=False)<=float(self.pressure_max))
        if(self.filter_by_ion_strength):
            dataframe = dataframe.filter(pl.col('ionic strength (M)').cast(pl.Float64, strict=False)>=float(self.ion_stength_min))
            dataframe = dataframe.filter(pl.col('ionic strength (M)').cast(pl.Float64, strict=False)<=float(self.ion_stength_max))

        return dataframe
    
    def filter_by_organism(self, dataframe):
        """
        Filter the data by organism of origin features such as
        superkingdom (Eukaryota, Prokaryota), organism common name etc
        """
        if(self.superkingdom=='All' and self.common_name=='All'):
            return dataframe
        
        if(self.superkingdom == 'All'):
            if(self.common_name!='non-human'):
                dataframe = dataframe.filter(pl.col('organism common name')==self.common_name)
            else:
                dataframe = dataframe.filter(pl.col('organism common name')!='human')

        else:
            dataframe = dataframe.filter(pl.col('organism superkingdom')==self.superkingdom)

        return dataframe


    def plot_data(self):
        """
        Go through the dataframe and extract the relevent data
        for the current user-selected option.
        This dataframe is then plotted as a histogram or a set
        of histograms.
        """


        if(self.overlays == 'Individual amino acid/atom 2D' or self.overlays == 'All amino acids for selected atom 2D'):
            dataframe, fig = self.plot2D()
        elif(self.overlays == 'Individual amino acid/atom 3D' or self.overlays == 'All amino acids for selected atom 3D'):
            dataframe, fig = self.plot3D()
        else:
            dataframe, fig = self.plot1D()
            
        
        return dataframe, fig
    


    def plot3D(self):
        """
        Determine which 3D data to plot in the 3D histogram and
        then plot this.
        """

        if(self.show_disordered and not self.show_all and not self.show_structured and not self.show_disordered_corrected and not self.show_disordered_corrected_referenced):
            structure = 'disordered'
        elif(self.show_disordered_corrected and not self.show_disordered and not self.show_disordered and not self.show_structured and not self.show_disordered_corrected_referenced):
            structure = 'disordered (corrected)'
        elif(self.show_disordered_corrected_referenced and not self.show_disordered and not self.show_disordered and not self.show_structured and not self.show_disordered_corrected):
                structure = 'disordered (corrected+referenced)'
        elif(self.show_all and not self.show_disordered and not self.show_structured and not self.show_disordered_corrected and not self.show_disordered_corrected):
            structure = 'all'
        elif(self.show_structured and not self.show_disordered and not self.show_all and not self.show_disordered_corrected and not self.show_disordered_corrected):
            structure = 'structured'
        else:
            # Return a warning to say that only one option for "Residues to plot" can be selected while the data selection is XXX
            st.error(body = f'Only one option for \"Residues to plot\" can be selected while the data selection is \"{self.overlays}\". Please select one option from \"Residues to plot\" and try again.',icon="🚨")

        if(self.overlays == 'Individual amino acid/atom 3D'):
            identifier = 'residue'
            if(self.filter_by_preceding):
                if(self.overlay_preceding==True):
                    identifier = 'preceding residue type'
            if(self.filter_by_following):
                if(self.overlay_following==True):
                    identifier = 'following residue type'
            fig = go.Figure()
            atom1, atom2, atom3 = self.atom_3D.split('-')
            dataframe1 = self.get_filtered_data(structure = structure, atom = atom1, residue = self.residue)
            dataframe2 = self.get_filtered_data(structure = structure, atom = atom2, residue = self.residue)
            dataframe3 = self.get_filtered_data(structure = structure, atom = atom3, residue = self.residue)
            dataframe = pl.concat([dataframe1, dataframe2, dataframe3], how='vertical')
            if(identifier == 'residue'):
                values = [self.residue]
            else:
                values = residues
            fig = self.plot_3D_histogram(fig, dataframe, atom_pairs=[self.atom_3D], values = values, filter_type = identifier, plot_scatter=False)

        else:
            atom1, atom2, atom3 = self.atom_3D.split('-')
            dataframe1 = self.get_filtered_data(structure = structure, atom = atom1, residue = '')
            dataframe2 = self.get_filtered_data(structure = structure, atom = atom2, residue = '')
            dataframe3 = self.get_filtered_data(structure = structure, atom = atom3, residue = '')
            dataframe = pl.concat([dataframe1, dataframe2, dataframe3], how='vertical')
            values = self.residues
            fig = go.Figure()
            fig = self.plot_3D_histogram(fig, dataframe, atom_pairs=[self.atom_3D], values=values, filter_type = 'residue', plot_scatter=False)


        return dataframe, fig

    def plot2D(self):
        """
        Determine which 2D data to plot in the 2D histogram and
        then plot this.
        """

        if(self.show_disordered and not self.show_all and not self.show_structured and not self.show_disordered_corrected and not self.show_disordered_corrected_referenced):
            structure = 'disordered'
        elif(self.show_disordered_corrected and not self.show_disordered and not self.show_structured and not self.show_all and not self.show_disordered_corrected_referenced):
            structure = 'disordered (corrected)'
        elif(self.show_disordered_corrected_referenced and not self.show_disordered and not self.show_structured and not self.show_all and not self.show_disordered and not self.show_disordered_corrected):
            structure = 'disordered (corrected+referenced)'
        elif(self.show_all and not self.show_disordered and not self.show_structured and not self.show_disordered_corrected and not self.show_disordered_corrected and not self.show_disordered_corrected_referenced):
            structure = 'all'
        elif(self.show_structured and not self.show_disordered and not self.show_all and not self.show_disordered_corrected and not self.show_disordered_corrected and not self.show_disordered_corrected_referenced):
            structure = 'structured'
        else:
            # Return a warning to say that only one option for "Residues to plot" can be selected while the data selection is XXX
            st.error(body = f'Only one option for \"Residues to plot\" can be selected while the data selection is \"{self.overlays}\". Please select one option from \"Residues to plot\" and try again.',icon="🚨")
            return None, None

        if(self.overlays == 'Individual amino acid/atom 2D'):
            identifier = 'residue'
            if(self.filter_by_preceding):
                if(self.overlay_preceding==True):
                    identifier = 'preceding residue type'
            if(self.filter_by_following):
                if(self.overlay_following==True):
                    identifier = 'following residue type'
            fig = go.Figure()
            if(self.atom_2D != 'H-C (HA-CA + HB-CB + HG-CG + HD-CD)'):
                atom1, atom2 = self.atom_2D.split(' ')[0].split('-')
                if(self.atom_2D == 'C-N (1-bond)'):
                    if(self.filter_by_preceding == True and self.overlay_preceding == False):
                        dataframe1 = self.get_filtered_data(structure = structure, atom = atom1, residue = self.preceding_residue)
                    else:
                        dataframe1 = self.get_filtered_data(structure = structure, atom = atom1, residue = '')
                    dataframe2 = self.get_filtered_data(structure = structure, atom = atom2, residue = self.residue)
                else:
                    dataframe1 = self.get_filtered_data(structure = structure, atom = atom1, residue = self.residue)
                    dataframe2 = self.get_filtered_data(structure = structure, atom = atom2, residue = self.residue)
                dataframe = pl.concat([dataframe1, dataframe2], how='vertical')
                if(identifier == 'residue'):
                    values = [self.residue]
                else:
                    values = residues
                fig = self.plot_2D_histogram(fig, dataframe, atom_pairs=[self.atom_2D], values = values, filter_type = identifier, plot_scatter=True)
            else:
                for k, pair in enumerate(['HA-CA', 'HB-CB', 'HG-CG', 'HD-CD']):
                    atom1, atom2 = pair.split(' ')[0].split('-')
                    dataframe1 = self.get_filtered_data(structure = structure, atom = atom1, residue = self.residue)
                    dataframe2 = self.get_filtered_data(structure = structure, atom = atom2, residue = self.residue)
                    dataframe = pl.concat([dataframe1, dataframe2], how='vertical')
                    if(k==0):
                        df_total = dataframe 
                    else:
                        df_total = pl.concat([df_total, dataframe])
                
                if(identifier == 'residue'):
                    values = [self.residue]
                else:
                    values = residues
                
                fig = self.plot_2D_histogram(fig, df_total, atom_pairs=['HA-CA', 'HB-CB', 'HG-CG', 'HD-CD'], values = values, filter_type = identifier, plot_scatter=True)

        else:
            if(self.atom_2D != 'H-C (HA-CA + HB-CB + HG-CG + HD-CD)'):
                atom1, atom2 = self.atom_2D.split(' ')[0].split('-')
                dataframe1 = self.get_filtered_data(structure = structure, atom = atom1, residue = '')
                dataframe2 = self.get_filtered_data(structure = structure, atom = atom2, residue = '')
                dataframe = pl.concat([dataframe1, dataframe2], how='vertical')
                values = self.residues
                fig = go.Figure()
                fig = self.plot_2D_histogram(fig, dataframe, atom_pairs=[self.atom_2D], values=values, filter_type = 'residue', plot_scatter=True)
            else:
                for k, pair in enumerate(['HA-CA', 'HB-CB', 'HG-CG', 'HD-CD']):
                    atom1, atom2 = pair.split(' ')[0].split('-')
                    dataframe1 = self.get_filtered_data(structure = structure, atom = atom1, residue = '')
                    dataframe2 = self.get_filtered_data(structure = structure, atom = atom2, residue = '')
                    dataframe = pl.concat([dataframe1, dataframe2], how='vertical')
                    if(k==0):
                        df_total = dataframe 
                    else:
                        df_total = pl.concat([df_total, dataframe])
                
                values = self.residues
                fig = go.Figure()
                fig = self.plot_2D_histogram(fig, df_total, atom_pairs=['HA-CA', 'HB-CB', 'HG-CG', 'HD-CD'], values = values, filter_type = 'residue', plot_scatter=True)


        return dataframe, fig
    
    def plot1D(self):
        """
        Determine which data to plot in the histogram and
        then plot this.
        """

        if(self.show_disordered and not self.show_all and not self.show_structured and not self.show_disordered_corrected and not self.show_disordered_corrected_referenced):
            structure = 'disordered'
        elif(self.show_disordered_corrected and not self.show_disordered and not self.show_structured and not self.show_all and not self.show_disordered_corrected_referenced):
            structure = 'disordered (corrected)'
        elif(self.show_disordered_corrected_referenced and not self.show_disordered and not self.show_structured and not self.show_all and not self.show_disordered_corrected):
            structure = 'disordered (corrected+referenced)'
        elif(self.show_all and not self.show_disordered and not self.show_structured and not self.show_disordered_corrected and not self.show_disordered_corrected_referenced):
            structure = 'all'
        elif(self.show_structured and not self.show_disordered and not self.show_all and not self.show_disordered_corrected and not self.show_disordered_corrected_referenced):
            structure = 'structured'
        else:
            if(self.overlays == 'Individual amino acid/atom'):
                dataframe, fig = self.plot_overlay()
            else:
                # Return a warning to say that only one option for "Residues to plot" can be selected while the data selection is XXX
                st.error(body = f'Only one option for \"Residues to plot\" can be selected while the data selection is \"{self.overlays}\". Please select one option from \"Residues to plot\" and try again.',icon="🚨")
                return None, None
            return dataframe, fig

        if(self.overlays == 'All amino acids for selected atom'):
            dataframe = self.get_filtered_data(structure=structure, atom=self.atom)
            title = f"Overlay Histogram across amino acids (atom={self.atom})"
            residues = dataframe.select("residue").collect().to_series().unique().to_numpy()
            identifier = "residue"
            values = residues
            color_map = color_dictionary
        elif(self.overlays == 'All atoms for selected amino acid'):
            dataframe = self.get_filtered_data(structure = structure, atom = '', residue = self.residue)
            title = f"Overlay Histogram across atoms (amino acid={self.residue})"
            atoms = dataframe.select("atom").collect().to_series().unique().to_numpy()
            identifier = "atom"
            values = atoms
            color_map = color_dictionary
        else:
            dataframe = self.get_filtered_data(structure = structure, atom = self.atom, residue = self.residue)
            title=f"Normalized Histogram for {self.residue}, {self.atom}"
            identifier = 'residue'
            if(self.filter_by_preceding):
                if(self.overlay_preceding==True):
                    identifier = 'preceding residue type'
            if(self.filter_by_following):
                if(self.overlay_following==True):
                    identifier = 'following residue type'

            values = dataframe.select(identifier).unique().collect().to_series().to_numpy()
            values_trimmed = []
            for i, value in enumerate(values):
                if(value in self.residues):
                    values_trimmed.append(value)
                elif(value==''):
                    values_trimmed.append('No residue')
                elif(value==','):
                    values_trimmed.append('No residue')
                else:
                    pass
            values = values_trimmed  


            color_map = color_dictionary
        
        fig = self.plot_histogram(dataframe, title, color=color_map, identifier = identifier, values=values)

        return dataframe, fig
    
    def plot_overlay(self):
        """
        Plot overlays of disordered/all-residues/structured-residues
        chemical shifts as a histogram.
        """
        dataframe_all = self.get_filtered_data(structure='all', atom=self.atom, residue=self.residue)
        dataframe_dis = self.get_filtered_data(structure='disordered', atom=self.atom, residue=self.residue)
        dataframe_dis_corrected = self.get_filtered_data(structure='disordered (corrected)', atom=self.atom, residue=self.residue)
        dataframe_dis_corrected_referenced = self.get_filtered_data(structure='disordered (corrected+referenced)', atom=self.atom, residue=self.residue)
        dataframe_struct = self.get_filtered_data(structure='structured', atom=self.atom, residue=self.residue)
        df_combined = pl.concat([dataframe_all, dataframe_dis, dataframe_struct, dataframe_dis_corrected, dataframe_dis_corrected_referenced], how='vertical')
        df_combined = df_combined.with_columns(pl.concat_str([pl.col("Dataset"),pl.lit(": amino acid="),pl.col("residue")]).alias("Group"))
        # values = df_combined.select("residue").unique().collect().to_series().to_numpy()
        color_map = color_dictionary
        flag='residue'



        



        residues_to_plot = []
        if(self.show_disordered):
            residues_to_plot.append('Disordered residues')
        if(self.show_disordered_corrected):
            residues_to_plot.append('Disordered residues (corrected)')
        if(self.show_disordered_corrected_referenced):
            residues_to_plot.append('Disordered residues (corrected+referenced)')
        if(self.show_all):
            residues_to_plot.append('All residues')
        if(self.show_structured):
            residues_to_plot.append('Structured residues')
        
        fig = self.plot_histogram_all(df_combined, residues_to_plot, colormap=color_map, flag=flag)

        return df_combined, fig
    

    def filter_atoms_2d(self, dataframe, atom1, atom2):
        """
        Filter the dataframe to 2D chemical shifts from atom1 and atom2 that come
        from the same residue in the same protein and bmrb id for the same conditions.

        Return the x and y values for chemical shifts of atom1 and atom2 
        """

        dataframe = dataframe.select(["BMRB entry ID", "residue", "residue number", "atom", "entity id", "temperature (K)", 'physical state', 'pH', 'pressure (atm)', 'ionic strength (M)', 'chemical shifts (ppm)'])
        dataframe = (
                dataframe.group_by(["BMRB entry ID",  "residue number", "entity id", "temperature (K)", 'physical state', 'pH', 'pressure (atm)', 'ionic strength (M)'])
                .agg([
                    pl.col('chemical shifts (ppm)').filter(pl.col('atom')==atom1).first().alias("xval"),
                    pl.col('chemical shifts (ppm)').filter(pl.col('atom')==atom2).first().alias("yval"),
                    pl.len().alias("group_size")
                ]).filter(pl.col('group_size')==2))
        
            
        x = dataframe.select("xval").collect().to_series().to_numpy()
        y = dataframe.select("yval").collect().to_series().to_numpy()

        return x, y
        
    
    def add_2d_contour_trace(self, fig, colormap, legendgroup, showlegend, x, y):
        """
        Add a 2D contour trace of the x,y chemical shift points
        """


        fig.add_trace(go.Histogram2dContour(
                x=x,
                y=y,
                contours=dict(coloring="lines"),
                colorscale=colormap,
                legendgroup=legendgroup,
                name=legendgroup,
                showscale=False,
                showlegend=showlegend,
                hoverinfo='skip',
                histnorm="probability density",
            ))

        
        fig.update_traces(xbins=dict(size=float(self.bin_width)))
        fig.update_traces(ybins=dict(size=float(self.bin_width2)))

        return fig
    

    def find_xmax_ymax(self, x, y):
        """
        For the x and y values which give the maximum of the histogram
        """


        try:
            x_edges = np.arange(x.min(), x.max() + float(self.bin_width), float(self.bin_width))
            y_edges = np.arange(y.min(), y.max() + float(self.bin_width2), float(self.bin_width2))
            hist, x_edges, y_edges = np.histogram2d(x, y, bins=[x_edges, y_edges])
            max_idx = np.unravel_index(np.argmax(hist), hist.shape)
            # Get the center coordinates of that bin
            x_max = (x_edges[max_idx[0]] + x_edges[max_idx[0]+1]) / 2
            y_max = (y_edges[max_idx[1]] + y_edges[max_idx[1]+1]) / 2
        
        except:
            x_max = np.median(x)
            y_max = np.median(y)

        return x_max, y_max



    def plot_2D_histogram(self, fig: go.Figure, dataframe, atom_pairs: List, values: List, filter_type: str, plot_scatter: bool) -> go.Figure:
        """
        Plot a contour plot/2D histogram showing the data that is in each
        dataframe.

        Parameters
        ----------
        fig : go.Figure
              Plotly figure object
        dataframe : DataFrame
                    Dataframe of chemical shifts for both atoms in the atom
                    2D
        atom_pairs : List
                     Pairs of atoms to form 2D histograms together with
                     (e.g. [HA-CA] or [HA-CA, HB-CB, HG-CG, HD-CD])
        values : list
                list of residues to loop through to plot the overlaid 2D histogram
                chemical shift distributions for atom 1 and atom 2 in the atom 2D
        filter_type : str
                      An identifier for how to filter the data (i.e. by residue is default
                      but could also be preceding residue type or following residue type)
        plot_scatter : bool
                       A flag to toggle plotting a scatter plot over the 2D histograms or not.
        
        

        Returns
        -------
        fig : go.Figure
              Plotly figure object
        
        """

        if(darkdetect.isDark()==False):
            colormaps = [['white', color] for color in colors]
        else:
            colormaps = [['#0f1117', color] for color in colors]
        point_colors = []
        point_values = []
        scatter_plots = []
        
        for i, value in enumerate(values):
            for k, pair in enumerate(atom_pairs):
                atom1, atom2 = pair.split(' ')[0].split('-')
                if(pair == 'C-N (1-bond)'):
                    df1 = dataframe.filter(pl.col('atom')==atom1)
                    df2 = dataframe.filter(pl.col('atom')==atom2)
                    if(filter_type == 'preceding residue type'):
                        df1 = df1.filter(pl.col('residue')==value)
                    elif(filter_type == 'following residue type'):
                        df2 = df2.filter(pl.col('following residue type')==value)
                else:
                    df = dataframe.filter(pl.col(filter_type)==value)
                    df1 = df.filter(pl.col('atom')==atom1)
                    df2 = df.filter(pl.col('atom')==atom2)

                if(self.atom_2D == 'C-N (1-bond)'):
                    # Need to correlate the C from the i-1 residue with the N of residue i
                    try:
                        if(self.overlay_preceding != True):
                            df1 = df1.filter(pl.col('following residue type')==value)
                            df1 = df1.with_columns((pl.col('residue number').cast(pl.Int32)+1).cast(pl.Utf8).alias('residue number'))
                        else:
                            df1 = df1.filter(pl.col('following residue type')==self.residue)
                            df1 = df1.with_columns((pl.col('residue number').cast(pl.Int32)+1).cast(pl.Utf8).alias('residue number'))
                    except:
                        df1 = df1.filter(pl.col('following residue type')==self.residue)
                        df1 = df1.with_columns((pl.col('residue number').cast(pl.Int32)+1).cast(pl.Utf8).alias('residue number'))


                d = pl.concat([df1, df2], how='vertical')
                x, y = self.filter_atoms_2d(d, atom1, atom2)
                mask = np.isfinite(x) & np.isfinite(y)
                x = x[mask]
                y = y[mask]
                if(len(x)<=1 or len(y)<=1):
                    continue

                if(len(atom_pairs)>1):
                    legendgroup = value
                    if(k==0):
                        showlegend = True
                    else:
                        showlegend = False
                else:
                    legendgroup = value + ', {} shifts'.format(len(x))
                    showlegend= True

                if(self.remove_outliers):
                    x = self.remove_outlier_values(x)
                    y = self.remove_outlier_values(y)

                fig = self.add_2d_contour_trace(fig, colormaps[i], legendgroup, showlegend, x, y)
                
                point_colors.append(colors[i])
                point_values.append(value)
                
                if(plot_scatter):
                    try:
                        x_max, y_max = self.find_xmax_ymax(x, y)

                        if(len(atom_pairs)==1):
                            text = legendgroup
                        else:
                            text = legendgroup + ' (' + pair + ')'
                        scatter_plots.append(go.Scatter(x=[x_max], y=[y_max], text=text, hoverinfo='text', mode='markers', name='', marker=dict(color=colors[i], size=6), showlegend=False, legendgroup=legendgroup))
                    except:
                        pass
        if(plot_scatter):
            for plot in scatter_plots:
                fig.add_trace(plot)

        if(len(atom_pairs)==1):
            xlabel = atom1 + ' Chemical Shift (ppm)'
            ylabel = atom2 + ' Chemical Shift (ppm)'
        else:
            xlabel = atom1[0] + ' Chemical Shift (ppm)'
            ylabel = atom2[0] + ' Chemical Shift (ppm)'

        fig.update_layout(xaxis = dict(title=xlabel, autorange='reversed'))
        fig.update_layout(yaxis = dict(title=ylabel, autorange='reversed'))

        return fig
    


    def filter_atoms_3d(self, dataframe, atom1, atom2, atom3):
        """
        Filter the dataframe to 2D chemical shifts from atom1, atom2 and atom3 that come
        from the same residue in the same protein and bmrb id for the same conditions.

        Return the x, y and z values for chemical shifts of atom1, atom2, atom3
        """

        dataframe = (
                dataframe.group_by(["BMRB entry ID", "residue number", "entity id", "temperature (K)", 'physical state', 'pH', 'pressure (atm)', 'ionic strength (M)', 'preceding residue type', 'following residue type'])
                .agg([
                    pl.col('chemical shifts (ppm)').filter(pl.col('atom')==atom1).first().alias("xval"),
                    pl.col('chemical shifts (ppm)').filter(pl.col('atom')==atom2).first().alias("yval"),
                    pl.col('chemical shifts (ppm)').filter(pl.col('atom')==atom3).first().alias("zval"),
                    pl.len().alias("group_size")
                ])
                .filter(pl.col("group_size") == 3)
            )

            
        x = dataframe.select("xval").collect().to_series().to_numpy()
        y = dataframe.select("yval").collect().to_series().to_numpy()
        z = dataframe.select("zval").collect().to_series().to_numpy()

        return x, y, z
    


    def add_3d_contour_trace(self, fig, colormap, legendgroup, showlegend, x, y, z):
        """
        Add a 2D contour trace of the x,y chemical shift points
        """

        if(self.atom_3D == 'HA-CA-N'):
            # Bin into a 3D histogram grid
            x_edges = np.arange(3.5, 5 + float(self.bin_width), float(self.bin_width))
            y_edges = np.arange(40, 65 + float(self.bin_width2), float(self.bin_width2))
            z_edges = np.arange(100, 135 + float(self.bin_width3), float(self.bin_width3))
        elif(self.atom_3D == 'H-N-CA'):
            # Bin into a 3D histogram grid
            x_edges = np.arange(5, 10 + float(self.bin_width), float(self.bin_width))
            y_edges = np.arange(100, 135 + float(self.bin_width2), float(self.bin_width2))
            z_edges = np.arange(40, 65 + float(self.bin_width3), float(self.bin_width3))
        elif(self.atom_3D == 'HA-CA-C'):
            # Bin into a 3D histogram grid
            x_edges = np.arange(3.5, 5 + float(self.bin_width), float(self.bin_width))
            y_edges = np.arange(40, 65 + float(self.bin_width2), float(self.bin_width2))
            z_edges = np.arange(170, 180 + float(self.bin_width3), float(self.bin_width3))


        hist, edges = np.histogramdd((x, y, z),  bins=[x_edges, y_edges, z_edges])

        # Compute voxel centers
        xc = (edges[0][:-1] + edges[0][1:]) / 2
        yc = (edges[1][:-1] + edges[1][1:]) / 2
        zc = (edges[2][:-1] + edges[2][1:]) / 2
        X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")

        # Flatten grid
        X, Y, Z = X.flatten(), Y.flatten(), Z.flatten()
        values = hist.flatten()

        def hex_to_rgb(hex_color: str):
            """Convert hex color string (e.g. '#1f77b4') to an (R, G, B) tuple."""
            hex_color = hex_color.lstrip("#")
            return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        
        rgb = hex_to_rgb(colormap[1])
        rgba = 'rgba('
        for val in rgb:
            rgba = rgba+str(val)+','
        rgba = rgba + '1)'
    

        # --- Base density (option 0) ---
        fig.add_trace(
            go.Volume(
                x=X,
                y=Y,
                z=Z,
                value=values,     # frequency density
                isomin=0,
                isomax=values.max(),
                opacity=1.0,      # low = more transparent
                surface_count=20, # smoother iso-surfaces
                colorscale=[[0, "rgba(255,255,255,0)"], [1, rgba]],
                showscale=False,
                name=legendgroup,
                showlegend=True,
            )
        )


        return fig
    

    def find_xmax_ymax_zmax(self, x, y, z):
        """
        For the x and y values which give the maximum of the histogram
        """
        """
        Add a 2D contour trace of the x,y chemical shift points
        """

        if(self.atom_3D == 'HA-CA-N'):
            # Bin into a 3D histogram grid
            x_edges = np.arange(3.5, 5 + float(self.bin_width), float(self.bin_width))
            y_edges = np.arange(40, 65 + float(self.bin_width2), float(self.bin_width2))
            z_edges = np.arange(100, 145 + float(self.bin_width3), float(self.bin_width3))
        elif(self.atom_3D == 'H-N-CA'):
            # Bin into a 3D histogram grid
            x_edges = np.arange(5, 10 + float(self.bin_width), float(self.bin_width))
            y_edges = np.arange(100, 130 + float(self.bin_width2), float(self.bin_width2))
            z_edges = np.arange(40, 65 + float(self.bin_width3), float(self.bin_width3))
        elif(self.atom_3D == 'HA-CA-C'):
            # Bin into a 3D histogram grid
            x_edges = np.arange(3.5, 5 + float(self.bin_width), float(self.bin_width))
            y_edges = np.arange(40, 65 + float(self.bin_width2), float(self.bin_width2))
            z_edges = np.arange(170, 180 + float(self.bin_width3), float(self.bin_width3))


        hist, edges = np.histogramdd((x, y, z),  bins=[x_edges, y_edges, z_edges])

        # Compute voxel centers
        xc = (edges[0][:-1] + edges[0][1:]) / 2
        yc = (edges[1][:-1] + edges[1][1:]) / 2
        zc = (edges[2][:-1] + edges[2][1:]) / 2

        max_idx = np.unravel_index(np.argmax(hist), hist.shape)
        # Get the center coordinates of that bin
        x_max = (xc[max_idx[0]] + xc[max_idx[0]+1]) / 2
        y_max = (yc[max_idx[1]] + yc[max_idx[1]+1]) / 2
        z_max = (zc[max_idx[2]] + zc[max_idx[2]+1]) / 2

        return x_max, y_max, z_max
    


    def plot_3D_histogram(self, fig: go.Figure, dataframe, atom_pairs: List, values: List, filter_type: str, plot_scatter: bool) -> go.Figure:
        """
        Plot a contour plot/2D histogram showing the data that is in each
        dataframe.

        Parameters
        ----------
        fig : go.Figure
              Plotly figure object
        dataframe : DataFrame
                    Dataframe of chemical shifts for both atoms in the atom
                    2D
        atom_pairs : List
                     Pairs of atoms to form 2D histograms together with
                     (e.g. [H-N-CA] or [HA-CA-C])
        values : list
                list of residues to loop through to plot the overlaid 2D histogram
                chemical shift distributions for atom 1 and atom 2 in the atom 2D
        filter_type : str
                      An identifier for how to filter the data (i.e. by residue is default
                      but could also be preceding residue type or following residue type)
        plot_scatter : bool
                       A flag to toggle plotting a scatter plot over the 2D histograms or not.
        
        

        Returns
        -------
        fig : go.Figure
              Plotly figure object
        
        """

        colormaps = [['white', color] for color in colors]
        point_colors = []
        point_values = []
        scatter_plots = []
        
        
        for i, value in enumerate(values):
            df = dataframe.filter(pl.col(filter_type)==value)
            for k, pair in enumerate(atom_pairs):
                atom1, atom2, atom3 = pair.split('-')
                df1 = df.filter(pl.col('atom')==atom1)
                df2 = df.filter(pl.col('atom')==atom2)
                df3 = df.filter(pl.col('atom')==atom3)
                d = pl.concat([df1, df2, df3], how='vertical')
                x, y, z = self.filter_atoms_3d(d, atom1, atom2, atom3)
                mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
                x = x[mask]
                y = y[mask]
                z = z[mask]
                if(len(x)==0 or len(y)==0 or len(z)==0):
                    continue

                if(len(atom_pairs)>1):
                    legendgroup = value
                    if(k==0):
                        showlegend = True
                    else:
                        showlegend = False
                else:
                    legendgroup = value + ', {} shifts'.format(len(x))
                    showlegend= True

                fig = self.add_3d_contour_trace(fig, colormaps[i], legendgroup, showlegend, x, y, z)

                
                point_colors.append(colors[i])
                point_values.append(value)
                
                if(plot_scatter):
                    x_max, y_max, z_max = self.find_xmax_ymax_zmax(x, y, z)

                if(plot_scatter):
                    if(len(atom_pairs)==1):
                        text = legendgroup
                    else:
                        text = legendgroup + ' (' + pair + ')'
                    scatter_plots.append(go.Scatter3d(x=[x_max], y=[y_max], z=[z_max], text=text, hoverinfo='text', mode='markers', name=text, marker=dict(color=colors[i], size=6), showlegend=False, legendgroup=legendgroup))

        if(plot_scatter):
            for plot in scatter_plots:
                fig.add_trace(plot)

        if(len(atom_pairs)==1):
            xlabel = atom1 + ' Chemical Shift (ppm)'
            ylabel = atom2 + ' Chemical Shift (ppm)'
            zlabel = atom3 + ' Chemical Shift (ppm)'
        else:
            xlabel = atom1[0] + ' Chemical Shift (ppm)'
            ylabel = atom2[0] + ' Chemical Shift (ppm)'
            zlabel = atom3[0] + ' Chemical Shift (ppm)'

        fig.update_layout(
            scene=dict(
                xaxis_title=xlabel,
                yaxis_title=ylabel,
                zaxis_title=zlabel
            )
        )

        return fig
    

    def remove_outlier_values(self, x):
        """
        Remove outliers +/- n*sigma from the chemical shifts

        Parameters
        ----------
        dataframe : pd.DataFrame
                    Dataframe containing the chemical shifts

        Returns
        -------
        x : np.array
              The chemical shift values with outliers removed
        
        """
        
        mean = np.mean(x)
        sigma = np.std(x)
        n = float(self.sigma_box)
        filter_arr = x > mean-n*sigma
        x = x[filter_arr]

        filter_arr = x < mean+n*sigma
        x = x[filter_arr]

        return x


    def plot_histogram(self, dataframe, title: str, color: List, identifier: str, values: List) -> go.Figure:
        """
        Create a histogram of the data in the dataframe

        Parameters
        ----------
        dataframe : pd.DataFrame
                    Dataframe containing the chemical shifts to be plotted
        title : str
                Title to give the figure
        color : List
                A list of colours to be used when overlaying the data for different
                atoms or amino acids
        identifier : str
                     An identifier to further refine the dataframe ('residue' or 'atom')
        values : List
                 List of residues/atoms to loop through and plot the data for

        Returns
        -------
        fig : go.Figure
              The output Plotly figure object
        
        """
        fig = go.Figure()
      
        for j, value in enumerate(values):
            if(value=='No residue'):
                val_identifier = ''
            else:
                val_identifier = value
            df = dataframe.filter(pl.col(identifier)==val_identifier)
            x = df.select("chemical shifts (ppm)").collect().to_series().to_numpy()
            if(self.remove_outliers):
                x = self.remove_outlier_values(x)
            fig.add_trace(go.Histogram(
                x=x,
                opacity=0.6,
                name=str(value) + ', {} shifts'.format(len(x)),
                marker_color = colors[j],
                histnorm="probability density",
                showlegend = True
            ))
        fig.update_traces(xbins=dict(size=float(self.bin_width)))
        fig.update_layout(barmode='overlay')
        if(len(values)==1):
            if (self.overlay_fit):
                n1 = 0
                if(self.show_disordered):
                    n1+=1
                if(self.show_all):
                    n1+=1
                if(self.show_disordered_corrected):
                    n1+=1
                if(self.show_disordered_corrected_referenced):
                    n1+=1
                if(self.show_structured):
                    n1+=1
                if(n1==1):
                    fit_class = fitter(dataframe, float(self.bin_width))
                    A, mu, sigma = fit_class.fit()
                    x1 = np.arange(min(dataframe.select('chemical shifts (ppm)').collect().to_series().to_numpy()),max(dataframe.select('chemical shifts (ppm)').collect().to_series().to_numpy()), 0.005)
                    y1 = fit_class.normal_dist(A,mu,sigma,x1)
                    df_fit = pl.DataFrame({'x':x1,'y':y1})
                    name = 'mean={:.2f}'.format(mu) + ', standard deviation={:.2f}'.format(sigma)
                    fig.add_trace(go.Scatter(x=x1,y=y1, mode='lines', name=name,line=go.scatter.Line(color=color[values[0]], width=2)))
                    if(self.overlay_potenci):
                        counts, bins = np.histogram(x, bins=int((max(x)-min(x))/float(self.bin_width)), density=True)
                        fig.add_trace(go.Scatter(
                        x=[self.potenci_shifts[self.residue][self.atom], self.potenci_shifts[self.residue][self.atom]],
                        y=[0, max(counts)],
                        mode="lines",
                        name='POTENCI: '+str(self.potenci_shifts[self.residue][self.atom]),
                        line=dict(color="black", width=3, dash="dash")
                        ))
                else:
                    st.error(body = 'Overlaying a gaussian is not currently implemented when more than one \"residues to plot\" option is selected',icon="🚨")
                    
        
            
            elif (self.overlay_potenci):
                counts, bins = np.histogram(x, bins=int((max(x)-min(x))/float(self.bin_width)), density=True)
                fig.add_trace(go.Scatter(
                x=[self.potenci_shifts[self.residue][self.atom], self.potenci_shifts[self.residue][self.atom]],
                y=[0, max(counts)],
                mode="lines",
                name='POTENCI: '+str(self.potenci_shifts[self.residue][self.atom]),
                line=dict(color="black", width=3, dash="dash")
                ))

    
        fig.update_layout(title=title)

        xlabel = 'Chemical Shift (ppm)'
        fig.update_layout(xaxis = dict(title=xlabel, autorange='reversed'))

        ylabel = 'Frequency Density'
        fig.update_layout(yaxis=dict(title=dict(text=ylabel)))

        return fig
    
    def plot_histogram_all(self, dataframe, residues_to_plot: List, colormap: List, flag: str) -> go.Figure:
        """
        Plot the data with different colours for each atom/residue type
        and different opacity for all/disordered residues

        Parameters
        ----------
        dataframe : pd.DataFrame
                    The dataframe containing the chemical shifts that need to be plotted.
        residues_to_plot : List
                           A list of the types of residues to plot (structured, disordered, all)
        colormap : List
                   A list of colours to be used for each atom or residue (atom/residue
                   dictated by flag)
        flag : str
               Either 'residue' or 'atom' and dictates whether to colour the plots by atom
               type or residue type.

        Returns
        -------
        fig : go.Figure
              The figure object generated by Plotly
        """
        fig = go.Figure()
        if(flag == 'atom'):
            for i, atom in enumerate(dataframe["atom"].unique().to_numpy()):
                for dataset_val in residues_to_plot:
                    filtered = dataframe.filter(pl.col("Dataset")==dataset_val)
                    if(dataset_val=='Disordered residues'):
                        opacity = 0.9
                    elif(dataset_val == 'Disordered residues (corrected)'):
                        opacity = 0.6
                    elif(dataset_val == 'Structured residues'):
                        opacity = 0.4
                    else:
                        opacity = 0.2

                    x = filtered.select("chemical shifts (ppm)").collect().to_series().to_numpy()
                    if(self.remove_outliers):
                        x = self.remove_outlier_values(x)

                    fig.add_trace(go.Histogram(
                        x=x,
                        name=f"{dataset_val}: atom={atom}" + ', {} shifts'.format(len(x))),
                        opacity=opacity,
                        marker_color = colormap[atom],
                        histnorm="probability density"
                    )
        elif(flag == 'residue'):
            for i, residue in enumerate(dataframe.select("residue").unique().collect().to_series().to_numpy()):
                for dataset_val in residues_to_plot:
                    filtered = dataframe.filter(pl.col("Dataset")==dataset_val)
                    if(dataset_val=='Disordered residues'):
                        opacity = 0.9
                    elif(dataset_val == 'Disordered residues (corrected)'):
                        opacity = 0.6
                    elif(dataset_val == 'Structured residues'):
                        opacity = 0.4
                    else:
                        opacity = 0.2
                    x = filtered.select("chemical shifts (ppm)").collect().to_series().to_numpy()
                    if(self.remove_outliers):
                        x = self.remove_outlier_values(x)
                    fig.add_trace(go.Histogram(
                        x=x,
                        name=f"{dataset_val}: amino acid={residue}"+ ', {} shifts'.format(len(x)),
                        opacity=opacity,
                        marker_color=colormap[residue],
                        histnorm="probability density"
                    ))

        fig.update_layout(barmode='overlay')
        fig.update_traces(xbins=dict(size=float(self.bin_width)))

        xlabel = 'Chemical Shift (ppm)'
        fig.update_layout(xaxis = dict(title=xlabel, autorange='reversed'))

        ylabel = 'Frequency Density'
        fig.update_layout(yaxis=dict(title=dict(text=ylabel)))
        return fig

    def convert_for_download(_self, _df):
        return _df.collect().write_csv().encode("utf-8")
    

# A class to fit a normal distribution to the chemical shift statistics
class fitter():
    def __init__(self, dataframe, bin_width: Union[int,float]):
        """
        The class will fit the data in the dataframe to a gaussian (enabling
        the mean/standard deviation of the distributions to be determined).

        Parameters
        ----------
        dataframe : pd.DataFrame
                    A dataframe containing the data to fit a gaussian distribution
                    too.
        bin_width : int or float
                    The width of the histogram bins currently selected (in units of ppm)
        """
        self.shifts = dataframe.select('chemical shifts (ppm)').collect().to_series().to_numpy()
        number_of_bins = int((max(self.shifts)-min(self.shifts))/bin_width)
        self.hist, bin_edges = np.histogram(self.shifts, bins=number_of_bins, density=True)
        self.bin_centres = (bin_edges[:-1]+bin_edges[1:])/2

    def func(self,p0: List) -> NDArray:
        """
        The function to fit the histogram too
        y = A*exp(-(x-mu)^2/sigma^2)

        Parameters
        ----------
        p0 : List
             List of parameters to govern the gaussian function
        
        """
        A, mu, sigma = p0
        return A*np.exp(-((mu-self.bin_centres)**2)/(sigma**2))
    
    def chi(self, p0):
        """
        Calculate the chi (residuals) between the histogram values and 
        the fitted gaussian function

        Parameters
        ----------
        p0 : List
             List of parameters to govern the gaussian function        
        """
        y_real = self.hist
        y_calc = self.func(p0)
        return y_real - y_calc
    
    def fit(self) -> List[Union[int,float]]:
        """
        Function that performs the fit on the data.
        """
        A_initial = np.max(self.hist)
        mu_initial = np.mean(self.shifts)
        sigma_initial = np.std(self.shifts)
        p0 = [A_initial, mu_initial, sigma_initial]
        A, mu, sigma = leastsq(self.chi,p0)[0]
        return A, mu, sigma
    
    def normal_dist(self, A, mu, sigma, x):
        """
        Evaluating the normal distribution of parameters
        A, mu and sigma over a range of points x.
        """
        return A*np.exp(-((x-mu)**2)/(sigma**2))



bmrb_dashboard()